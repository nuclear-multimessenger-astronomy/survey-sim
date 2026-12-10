"""Fiesta Bu2026 kilonova model adapter for survey-sim.

Wraps fiestaEM's FluxModel surrogate to produce per-band apparent magnitudes
interpolated to actual survey observation times.
"""

import numpy as np
import jax
import jax.numpy as jnp

from fiesta.inference.lightcurve_model import FluxModel
from survey_sim.survey_config import ZTF_BAND_MAP, LSST_BAND_MAP, columnar_batch_predict, resolve_band_map
from survey_sim.survey_sim import interpolate_batch_grids

# Backward compatibility alias
_BAND_TO_FIESTA = LSST_BAND_MAP
_FIESTA_TO_BAND = {v: k for k, v in _BAND_TO_FIESTA.items()}
FIESTA_FILTERS = list(_BAND_TO_FIESTA.values())


class FiestaKNModel:
    """Adapter wrapping fiesta FluxModel('Bu2026_MLP') for survey-sim.

    The ``predict(params)`` interface matches what ``PythonCallbackModel``
    expects: it receives a dict of model parameters plus observation context
    keys (``_obs_times_mjd``, ``_obs_bands``, ``_t_exp``), and returns
    ``(times, {band: mags})`` where times and mags are aligned to the
    observation schedule.

    Parameters
    ----------
    name : str
        Fiesta surrogate name (default ``"Bu2026_MLP"``).
    survey : str, optional
        Survey identifier (e.g. ``"ztf"`` or ``"lsst"``/``"rubin"``). Defaults to ``"ztf"``.
    filters : list[str] or None
        Explicit list of Fiesta filter names (e.g. ``['ztfg', 'ztfr']``).
    band_map : dict[str, str] or None
        Custom mapping from survey short band names to fiesta filter names.
    """

    apply_host_extinction = True

    def __init__(self, name="Bu2026_MLP", survey=None, filters=None, band_map=None, max_phase_days=25.0):
        """Load the fiesta neural surrogate and precompile sliced JAX/XLA ``vmap`` predictors."""
        self.band_map = resolve_band_map(
            survey=survey, band_map=band_map, filters=filters, default_survey="ztf"
        )
        self.reverse_map = {v: k for k, v in self.band_map.items()}
        fiesta_filters = list(self.band_map.values())
        self.model = FluxModel(name, filters=fiesta_filters)
        self.filters = fiesta_filters
        self.max_phase_days = float(max_phase_days)
        self.min_phase_days = (
            max(0.0, float(self.model.times[0]) - 1e-4)
            if hasattr(self.model, "times") and len(self.model.times) > 0
            else 0.0
        )

        # Precompile a zero-ULP optical-sliced vmap predictor for z <= 2.0 when wrapping real
        # fiesta FluxModel instances (avoids evaluating far-UV/far-IR frequency bins and avoids
        # XLA recompilation on tail chunks). Falls back cleanly to `model.vpredict` otherwise.
        self._z_slice_cap = 2.0
        self._jit_vpredict_sliced = None
        self._orig_jit_vpredict_sliced = None
        self._jit_nn_tile_256 = None
        self._jit_conv_only = None
        self._abs_mag_table_cache = {}
        if all(
            hasattr(self.model, attr)
            for attr in ("nus", "times", "Filters", "project_input", "compute_output", "project_output")
        ):
            nus_np = np.asarray(self.model.nus, dtype=np.float64)
            min_f_nu = min(float(np.min(np.asarray(F.nus))) for F in self.model.Filters)
            max_f_nu = max(float(np.max(np.asarray(F.nus))) for F in self.model.Filters)
            nu_lo = max(0, int(np.searchsorted(nus_np, min_f_nu) - 2))
            nu_hi = min(
                len(nus_np),
                int(np.searchsorted(nus_np, max_f_nu * (1.0 + self._z_slice_cap)) + 2),
            )
            nus_sub = self.model.nus[nu_lo:nu_hi]
            times_src = self.model.times
            model = self.model

            def _conv_spectrum(y_sub, z, dl):
                mJys_obs = jnp.power(10.0, y_sub) * (1.0 + z)
                nus_obs = nus_sub / (1.0 + z)
                times_obs = times_src * (1.0 + z)
                mag_abs = jnp.array([F.get_mag(mJys_obs, nus_obs) for F in model.Filters])
                mag_app = mag_abs + 5.0 * jnp.log10(dl * 1e5)
                return times_obs, mag_app

            @jax.jit
            def _sliced_vpredict(X_arr, zs, dls):
                def one(x, z, dl):
                    y_sub = model.project_output(model.compute_output(model.project_input(x)))[
                        nu_lo:nu_hi, :
                    ]
                    return _conv_spectrum(y_sub, z, dl)

                return jax.vmap(one)(X_arr, zs, dls)

            @jax.jit
            def _nn_tile_256(X_arr):
                return jax.vmap(
                    lambda x: model.project_output(model.compute_output(model.project_input(x)))[
                        nu_lo:nu_hi, :
                    ]
                )(X_arr)

            @jax.jit
            def _conv_only(y_sub, zs, dls):
                return jax.vmap(lambda z, dl: _conv_spectrum(y_sub, z, dl))(zs, dls)

            self._jit_vpredict_sliced = _sliced_vpredict
            self._orig_jit_vpredict_sliced = _sliced_vpredict
            self._jit_nn_tile_256 = _nn_tile_256
            self._jit_conv_only = _conv_only

    def min_abs_mag_table(self, fixed_params, vary_inclination, z_max):
        """Return `(z_hi, bin_lower_bounds)` conservative M_min(z) lookup for FixedBu2026 Filter 2."""
        if (
            self._jit_vpredict_sliced is None
            or self._jit_vpredict_sliced is not self._orig_jit_vpredict_sliced
            or z_max <= 0.0
            or z_max > self._z_slice_cap
        ):
            return None
        key = (
            tuple(sorted((k, float(v)) for k, v in fixed_params.items())),
            bool(vary_inclination),
            float(z_max),
        )
        cached = self._abs_mag_table_cache.get(key)
        if cached is not None:
            return cached

        model_param_names = list(self.model.parameter_names)
        z_hi = min(float(z_max) * 1.05, self._z_slice_cap)
        if not vary_inclination and self._jit_nn_tile_256 is not None and self._jit_conv_only is not None:
            x0 = np.array([[fixed_params.get(n, 0.0) for n in model_param_names]], dtype=np.float32)
            y0 = self._jit_nn_tile_256(jnp.asarray(np.repeat(x0, 256, axis=0)))[0]
            z_nodes = np.linspace(0.0, z_hi, 256, dtype=np.float32)
            dl_10pc = np.full(256, 1e-5, dtype=np.float32)
            _, m_grid = self._jit_conv_only(y0, jnp.asarray(z_nodes), jnp.asarray(dl_10pc))
            m_min_nodes = np.asarray(m_grid, dtype=np.float64).min(axis=(1, 2))
            bin_bounds = (np.minimum(m_min_nodes[:-1], m_min_nodes[1:]) - 0.15).tolist()
        else:
            n_z, n_i = 16, 16
            z_nodes = np.linspace(0.0, z_hi, n_z, dtype=np.float32)
            iota_nodes = np.linspace(0.0, np.pi / 2.0, n_i, dtype=np.float32)
            X_grid = np.zeros((n_z * n_i, len(model_param_names)), dtype=np.float32)
            for col_idx, name in enumerate(model_param_names):
                if name == "inclination_EM":
                    X_grid[:, col_idx] = np.tile(iota_nodes, n_z)
                else:
                    X_grid[:, col_idx] = np.float32(fixed_params.get(name, 0.0))
            z_flat = np.repeat(z_nodes, n_i)
            dl_flat = np.full(n_z * n_i, 1e-5, dtype=np.float32)
            _, m_grid = self._jit_vpredict_sliced(
                jnp.asarray(X_grid), jnp.asarray(z_flat), jnp.asarray(dl_flat)
            )
            m_min_nodes = (
                np.asarray(m_grid, dtype=np.float64)
                .reshape(n_z, n_i, len(self.model.filters), -1)
                .min(axis=(1, 2, 3))
            )
            bin_bounds = (np.minimum(m_min_nodes[:-1], m_min_nodes[1:]) - 0.35).tolist()

        res = (float(z_hi), bin_bounds)
        self._abs_mag_table_cache[key] = res
        return res

    def predict(self, params):
        """Evaluate the Bu2026 kilonova model at observation times.

        Parameters
        ----------
        params : dict
            Must contain the Bu2026 physical parameters
            (``log10_mej_dyn``, ``v_ej_dyn``, ``Ye_dyn``,
            ``log10_mej_wind``, ``v_ej_wind``, ``Ye_wind``,
            ``inclination_EM``), plus ``luminosity_distance``,
            ``redshift``, and the observation context keys
            ``_obs_times_mjd``, ``_obs_bands``, ``_t_exp``.

        Returns
        -------
        (list[float], dict[str, list[float]])
            Observation times (MJD) and per-band apparent magnitudes
            interpolated to those times. Bands use survey-sim short names.
        """
        obs_times_mjd = np.asarray(params["_obs_times_mjd"], dtype=np.float64)
        obs_bands = list(params["_obs_bands"])
        t_exp = float(params["_t_exp"])
        redshift = float(params["redshift"])

        # FluxModel.predict returns observer-frame model_times (already multiplied by 1 + z
        # alongside exact 2D spectral K-corrections inside fiestaEM).
        obs_elapsed_days = obs_times_mjd - t_exp

        # Build fiesta input dict (jax scalars).
        fiesta_params = {}
        for key in self.model.parameter_names:
            fiesta_params[key] = jnp.float32(params[key])
        fiesta_params["luminosity_distance"] = jnp.float32(params["luminosity_distance"])
        fiesta_params["redshift"] = jnp.float32(redshift)

        # Call fiesta — returns (times_obs_days, {fiesta_filter: mags_array}).
        model_times, model_mags = self.model.predict(fiesta_params)
        model_times = np.asarray(model_times, dtype=np.float64)

        # Interpolate fiesta observer-frame grid directly at observer elapsed times.
        t_upper = min(self.max_phase_days * (1.0 + redshift), float(model_times[-1]))
        t_lower = max(0.0, float(model_times[0]))
        out_of_bounds = (obs_elapsed_days < t_lower) | (obs_elapsed_days > t_upper)
        result_mags = {}
        for fiesta_filt, short_band in self.reverse_map.items():
            if fiesta_filt not in model_mags:
                continue
            grid_mags = np.asarray(model_mags[fiesta_filt], dtype=np.float64)
            interp_all = np.interp(obs_elapsed_days, model_times, grid_mags, left=99.0, right=99.0)
            interp_all = np.where(out_of_bounds, 99.0, interp_all)
            result_mags[short_band] = interp_all.tolist()

        # For bands not covered by fiesta, fill with 99.
        unique_bands = set(obs_bands)
        for band in unique_bands:
            if band not in result_mags:
                result_mags[band] = [99.0] * len(obs_times_mjd)

        return (obs_times_mjd.tolist(), result_mags)

    def batch_predict(self, params_list, chunk_size=2048):
        """Evaluate a list of parameter dicts by delegating to :meth:`batch_evaluate_arrays`.

        Delegates via :func:`survey_sim.survey_config.columnar_batch_predict` so
        the dict-list and columnar pipeline paths share identical JAX evaluation
        and Rust interpolation semantics. ``chunk_size`` is accepted for
        backwards-compatible signatures; internal evaluation chunks use ``2048``
        rows padded to static XLA buckets.
        """
        return columnar_batch_predict(self, params_list)

    def batch_evaluate_arrays(self, redshifts, d_ls, peak_mags,
                              param_names, param_arrays,
                              obs_times_flat, obs_bands_flat, obs_counts,
                              t_exps, min_pad_bucket=64):
        """Columnar batch evaluation of Bu2026 kilonova light curves.

        Called by ``PythonCallbackModel.batch_evaluate_columnar`` and
        :meth:`batch_predict` to avoid per-transient Python dict overhead. Uses
        optical frequency slicing for ``z <= 2.0``, static XLA padding buckets
        ``(64, 256, 512, 2048)`` constrained by ``min_pad_bucket``, fixed-7D
        neural-network output reuse (``_jit_nn_tile_256`` + ``_jit_conv_only``)
        when all transients share identical physical parameters and
        ``max(N, min_pad_bucket) >= 256``, and parallel Rust linear
        interpolation via ``interpolate_batch_grids``.

        Parameters
        ----------
        redshifts : array-like of float, shape (N,)
            Source redshifts.
        d_ls : array-like of float, shape (N,)
            Luminosity distances in Mpc.
        peak_mags : array-like of float, shape (N,)
            Unused placeholder for the columnar interface (Bu2026 predicts
            physical apparent magnitudes directly from ejecta parameters).
        param_names : sequence of str, length P
            Names of the model parameter columns (e.g. ``log10_mej_dyn``,
            ``v_ej_dyn``, ``Ye_dyn``, ``log10_mej_wind``, ``v_ej_wind``,
            ``Ye_wind``, ``inclination_EM``). Missing model keys default to
            ``0.0``.
        param_arrays : sequence of array-like of float, length P
            One length-``N`` array per entry in ``param_names``.
        obs_times_flat : array-like of float, shape (M,)
            Concatenated observer-frame MJD observation times (``M = sum(obs_counts)``).
        obs_bands_flat : sequence of str, length M
            Observer-frame filter/band names aligned with ``obs_times_flat``.
        obs_counts : array-like of int, shape (N,)
            Number of observations belonging to each transient.
        t_exps : array-like of float, shape (N,)
            Explosion/merger times in MJD.
        min_pad_bucket : int, default 64
            Minimum static XLA padding bucket size selected from
            ``(64, 256, 512, 2048)`` for ``N < 2048``.

        Returns
        -------
        tuple[numpy.ndarray, dict[str, numpy.ndarray | list[float]], numpy.ndarray]
            ``(obs_times_flat, result_mags, obs_counts)`` where ``result_mags``
            maps each short survey band name to a length-``M`` flat magnitude
            array (with ``99.0`` for out-of-range phases or unmodeled bands).
        """
        N = len(redshifts)
        if N == 0:
            return (np.empty(0, dtype=np.float64), {band: [] for band in set(obs_bands_flat)}, np.empty(0, dtype=np.int64))
        redshifts = np.asarray(redshifts, dtype=np.float64)
        d_ls = np.asarray(d_ls, dtype=np.float64)
        t_exps = np.asarray(t_exps, dtype=np.float64)
        obs_times_flat = np.asarray(obs_times_flat, dtype=np.float64)
        obs_counts = np.asarray(obs_counts, dtype=np.int64)
        param_names = list(param_names)
        param_dict = {name: np.asarray(arr, dtype=np.float64) for name, arr in zip(param_names, param_arrays)}

        # GPU vmap / JIT call in fixed-size padded chunks to avoid tail XLA recompilation.
        # For small batches (N < CHUNK, e.g. ToO or skymap runs), pad to bounded buckets
        # so small-N evaluations avoid 2048-row compute overhead while keeping <= 4 static shapes.
        CHUNK = 2048
        _PAD_BUCKETS = (64, 256, 512, 2048)
        pad_buckets = tuple(b for b in _PAD_BUCKETS if b >= int(min_pad_bucket)) or (2048,)
        use_sliced = (
            self._jit_vpredict_sliced is not None
            and float(redshifts.max()) <= self._z_slice_cap
        )

        if use_sliced:
            model_param_names = list(self.model.parameter_names)
            X_mat_np = np.zeros((N, len(model_param_names)), dtype=np.float32)
            for col_idx, name in enumerate(model_param_names):
                if name in param_dict:
                    X_mat_np[:, col_idx] = param_dict[name].astype(np.float32)
            zs_f32 = redshifts.astype(np.float32)
            dls_f32 = d_ls.astype(np.float32)

            fixed_7d = (
                self._jit_vpredict_sliced is self._orig_jit_vpredict_sliced
                and self._jit_nn_tile_256 is not None
                and self._jit_conv_only is not None
                and max(N, int(min_pad_bucket)) >= 256
                and bool(np.all(X_mat_np == X_mat_np[0]))
            )
            y0_fixed = (
                self._jit_nn_tile_256(jnp.asarray(np.repeat(X_mat_np[0:1], 256, axis=0)))[0]
                if fixed_7d
                else None
            )

            time_chunks = []
            mag_chunks = {filt: [] for filt in self.reverse_map}
            filt_names = list(self.model.filters)
            for c0 in range(0, N, CHUNK):
                c1 = min(c0 + CHUNK, N)
                n_c = c1 - c0
                pad_target = (
                    CHUNK
                    if (n_c == CHUNK or N >= CHUNK)
                    else next(b for b in pad_buckets if b >= n_c)
                )
                pad_n = pad_target - n_c
                z_pad = np.concatenate([zs_f32[c0:c1], np.repeat(zs_f32[c0 : c0 + 1], pad_n)]) if pad_n > 0 else zs_f32[c0:c1]
                dl_pad = np.concatenate([dls_f32[c0:c1], np.repeat(dls_f32[c0 : c0 + 1], pad_n)]) if pad_n > 0 else dls_f32[c0:c1]
                if fixed_7d:
                    t_chunk, m_chunk = self._jit_conv_only(
                        y0_fixed, jnp.asarray(z_pad), jnp.asarray(dl_pad)
                    )
                else:
                    X_pad = np.vstack([X_mat_np[c0:c1], np.repeat(X_mat_np[c0 : c0 + 1], pad_n, axis=0)]) if pad_n > 0 else X_mat_np[c0:c1]
                    t_chunk, m_chunk = self._jit_vpredict_sliced(
                        jnp.asarray(X_pad), jnp.asarray(z_pad), jnp.asarray(dl_pad)
                    )
                time_chunks.append(np.asarray(t_chunk[:n_c], dtype=np.float64))
                m_chunk_np = np.asarray(m_chunk[:n_c], dtype=np.float64)
                for f_idx, filt in enumerate(filt_names):
                    if filt in mag_chunks:
                        mag_chunks[filt].append(m_chunk_np[:, f_idx, :])
        else:
            X_all = {}
            for name in self.model.parameter_names:
                if name in param_dict:
                    X_all[name] = jnp.array(param_dict[name], dtype=jnp.float32)
                else:
                    X_all[name] = jnp.zeros(N, dtype=jnp.float32)
            X_all["luminosity_distance"] = jnp.array(d_ls, dtype=jnp.float32)
            X_all["redshift"] = jnp.array(redshifts, dtype=jnp.float32)

            time_chunks = []
            mag_chunks = {filt: [] for filt in self.reverse_map}
            for c0 in range(0, N, CHUNK):
                c1 = min(c0 + CHUNK, N)
                X_chunk = {k: v[c0:c1] for k, v in X_all.items()}
                t_chunk, m_chunk = self.model.vpredict(X_chunk)
                time_chunks.append(np.asarray(t_chunk, dtype=np.float64))
                for filt in self.reverse_map:
                    if filt in m_chunk:
                        mag_chunks[filt].append(np.asarray(m_chunk[filt], dtype=np.float64))
            del X_all

        model_times_batch = np.concatenate(time_chunks, axis=0)  # (N, T)
        del time_chunks
        model_mags_np = {filt: np.concatenate(chunks, axis=0)
                         for filt, chunks in mag_chunks.items() if chunks}
        del mag_chunks

        total_obs = int(obs_counts.sum())
        band_pairs = [
            (short_band, np.ascontiguousarray(model_mags_np[fiesta_filt], dtype=np.float64))
            for fiesta_filt, short_band in self.reverse_map.items()
            if fiesta_filt in model_mags_np
        ]
        result_mags = interpolate_batch_grids(
            np.ascontiguousarray(model_times_batch, dtype=np.float64),
            band_pairs,
            obs_times_flat,
            obs_counts,
            redshifts,
            t_exps,
            self.max_phase_days,
        )
        for band in set(obs_bands_flat):
            if band not in result_mags:
                result_mags[band] = [99.0] * total_obs

        return (obs_times_flat, result_mags, obs_counts)
