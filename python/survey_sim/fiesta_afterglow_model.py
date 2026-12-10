"""Fiesta GRB afterglow model adapter for survey-sim.

Wraps fiestaEM's FluxModel surrogate (blastwave_gaussian_CVAE or
blastwave_rs_gaussian_CVAE) to produce per-band apparent magnitudes
interpolated to actual survey observation times.
"""

import numpy as np
import jax
import jax.numpy as jnp

from fiesta.inference.lightcurve_model import FluxModel
from survey_sim.survey_config import ZTF_BAND_MAP, LSST_BAND_MAP, columnar_batch_predict, resolve_band_map
from survey_sim.survey_sim import interpolate_batch_grids

# Gamma-ray efficiency for converting E_gamma_iso -> E_kinetic_iso.
ETA_GAMMA = 0.15


class FiestaAfterglowModel:
    """Adapter wrapping fiesta FluxModel for GRB afterglow surrogates.

    Parameters
    ----------
    name : str
        Fiesta surrogate name. Default: ``"blastwave_gaussian_CVAE"`` (FS only).
    band_map : dict[str, str]
        Mapping from survey-sim short band names to sncosmo/fiesta filter names.
    eta : float
        Gamma-ray efficiency for E_kinetic = E_gamma * (1-eta)/eta.
    default_duration : float
        Default log10(duration) in seconds for RS model.
    """

    # CSV column name -> fiesta parameter name mapping
    _CSV_TO_FIESTA = {
        "theta_v": "inclination_EM",
        "logn0": "log10_n0",
        "p": "p",
        "logepse": "log10_epsilon_e",
        "logepsB": "log10_epsilon_B",
    }

    apply_host_extinction = True

    def __init__(self, name="blastwave_gaussian_CVAE", survey=None, filters=None, band_map=None,
                 eta=ETA_GAMMA, default_duration=4.0, max_phase_days=100.0):
        """Load the fiesta afterglow surrogate and warm up scalar and batched JAX ``vmap`` predictors."""
        self.band_map = resolve_band_map(
            survey=survey, band_map=band_map, filters=filters, default_survey="ztf"
        )
        self.reverse_map = {v: k for k, v in self.band_map.items()}
        fiesta_filters = list(self.band_map.values())

        self.model = FluxModel(name, filters=fiesta_filters)
        self.eta = eta
        self.default_duration = default_duration
        self.max_phase_days = float(max_phase_days)
        self.min_phase_days = (
            max(0.0, float(self.model.times[0]) - 1e-4)
            if hasattr(self.model, "times") and len(self.model.times) > 0
            else 0.0
        )
        self.has_rs = "log10_RB" in self.model.parameter_names

        # Store parameter bounds for vectorized clamping.
        self.param_bounds = {}
        for k, v in self.model.parameter_distributions.items():
            self.param_bounds[k] = (v[0], v[1])

        # Warm up JIT with a dummy call.
        self._warmup()

    def _warmup(self):
        """Pre-compile JIT for scalar and vmap paths."""
        dummy = {}
        for name in self.model.parameter_names:
            lo, hi = self.param_bounds.get(name, (0.0, 1.0))
            dummy[name] = jnp.float32((lo + hi) / 2)
        dummy["luminosity_distance"] = jnp.float32(100.0)
        dummy["redshift"] = jnp.float32(0.1)
        _ = self.model.predict(dummy)

        # Warmup vmap with batch of 2.
        X = {}
        for name in self.model.parameter_names:
            lo, hi = self.param_bounds.get(name, (0.0, 1.0))
            X[name] = jnp.array([(lo + hi) / 2, (lo + hi) / 2], dtype=jnp.float32)
        X["luminosity_distance"] = jnp.array([100.0, 100.0], dtype=jnp.float32)
        X["redshift"] = jnp.array([0.1, 0.1], dtype=jnp.float32)
        _ = self.model.vpredict(X)

    def _map_params_vectorized(self, param_names, param_arrays, N):
        """Vectorized parameter mapping from CSV columns to fiesta params.

        Parameters
        ----------
        param_names : list[str]
            CSV column names.
        param_arrays : list[array]
            Parallel arrays of parameter values, each length N.
        N : int
            Number of transients.

        Returns
        -------
        dict[str, jnp.array]
            Fiesta parameter arrays ready for vpredict.
        """
        # Build lookup: csv_name -> numpy array
        csv = {name: np.asarray(arr, dtype=np.float64) for name, arr in zip(param_names, param_arrays)}
        eta = self.eta

        # Derived parameters
        eiso = csv.get("Eiso", np.ones(N))
        log10_E0 = np.log10(eiso * (1.0 - eta) / eta)
        gamma_0 = csv.get("Gamma_0", np.full(N, 100.0))
        log10_lf = np.log10(gamma_0)
        logthc = csv.get("logthc", np.zeros(N))
        theta_core = np.power(10.0, logthc)

        fiesta = {}
        fiesta["inclination_EM"] = csv.get("theta_v", np.zeros(N))
        fiesta["log10_E0"] = log10_E0
        fiesta["thetaCore"] = theta_core
        fiesta["log10_n0"] = csv.get("logn0", np.zeros(N))
        fiesta["p"] = csv.get("p", np.full(N, 2.3))
        fiesta["log10_epsilon_e"] = csv.get("logepse", np.full(N, -1.0))
        fiesta["log10_epsilon_B"] = csv.get("logepsB", np.full(N, -2.0))
        fiesta["log10_lf"] = log10_lf

        if self.has_rs:
            logepsB_rvs = csv.get("logepsB_rvs", csv.get("logepsB", np.full(N, -2.0)))
            logepsB = csv.get("logepsB", np.full(N, -2.0))
            fiesta["log10_RB"] = logepsB_rvs - logepsB
            fiesta["log10_duration"] = csv.get(
                "log10_duration", np.full(N, self.default_duration)
            )

        # Clamp to surrogate bounds
        for name in fiesta:
            if name in self.param_bounds:
                lo, hi = self.param_bounds[name]
                fiesta[name] = np.clip(fiesta[name], lo, hi)

        # Convert to jnp float32
        return {k: jnp.array(v, dtype=jnp.float32) for k, v in fiesta.items()}

    def predict(self, params):
        """Single-transient evaluation (for PythonCallbackModel fallback)."""
        obs_times_mjd = np.asarray(params["_obs_times_mjd"], dtype=np.float64)
        t_exp = float(params["_t_exp"])
        redshift = float(params["redshift"])
        obs_elapsed_days = obs_times_mjd - t_exp

        # Map params
        eta = self.eta
        eiso = float(params["Eiso"])
        fiesta_params = {
            "inclination_EM": jnp.float32(float(params.get("theta_v", 0.0))),
            "log10_E0": jnp.float32(np.log10(eiso * (1.0 - eta) / eta)),
            "thetaCore": jnp.float32(10.0 ** float(params["logthc"])),
            "log10_n0": jnp.float32(float(params["logn0"])),
            "p": jnp.float32(float(params["p"])),
            "log10_epsilon_e": jnp.float32(float(params["logepse"])),
            "log10_epsilon_B": jnp.float32(float(params["logepsB"])),
            "log10_lf": jnp.float32(np.log10(float(params["Gamma_0"]))),
            "luminosity_distance": jnp.float32(params["luminosity_distance"]),
            "redshift": jnp.float32(redshift),
        }
        # Clamp
        for name in fiesta_params:
            if name in self.param_bounds:
                lo, hi = self.param_bounds[name]
                fiesta_params[name] = jnp.clip(fiesta_params[name], lo, hi)

        if self.has_rs:
            log10_RB = float(params.get("logepsB_rvs", params["logepsB"])) - float(params["logepsB"])
            fiesta_params["log10_RB"] = jnp.float32(np.clip(log10_RB, *self.param_bounds.get("log10_RB", (-10, 10))))
            fiesta_params["log10_duration"] = jnp.float32(np.clip(
                float(params.get("log10_duration", self.default_duration)),
                *self.param_bounds.get("log10_duration", (0, 10))
            ))

        model_times, model_mags = self.model.predict(fiesta_params)
        model_times = np.asarray(model_times, dtype=np.float64)

        t_upper = min(self.max_phase_days * (1.0 + redshift), float(model_times[-1]))
        t_lower = max(0.0, float(model_times[0]))
        out_of_bounds = (obs_elapsed_days < t_lower) | (obs_elapsed_days > t_upper)
        result_mags = {}
        for fiesta_filt, short_band in self.reverse_map.items():
            if fiesta_filt not in model_mags:
                continue
            grid_mags = np.asarray(model_mags[fiesta_filt], dtype=np.float64)
            interp_mags = np.interp(obs_elapsed_days, model_times, grid_mags, left=99.0, right=99.0)
            result_mags[short_band] = np.where(out_of_bounds, 99.0, interp_mags).tolist()

        for band in set(params["_obs_bands"]):
            if band not in result_mags:
                result_mags[band] = [99.0] * len(obs_times_mjd)

        return (obs_times_mjd.tolist(), result_mags)

    def batch_predict(self, params_list, chunk_size=4096):
        """Evaluate a list of parameter dicts by delegating to :meth:`batch_evaluate_arrays`.

        Delegates via :func:`survey_sim.survey_config.columnar_batch_predict` so
        the dict-list and columnar pipeline paths share identical vectorized
        parameter mapping, JAX ``vmap`` evaluation, and Rust interpolation.
        ``chunk_size`` is retained for signature compatibility; internal JAX
        chunks scale with filter count as ``max(512, 4096 // n_bands)``.
        """
        return columnar_batch_predict(self, params_list)

    def batch_evaluate_arrays(self, redshifts, d_ls, peak_mags,
                              param_names, param_arrays,
                              obs_times_flat, obs_bands_flat, obs_counts,
                              t_exps):
        """Columnar batch evaluation of Fiesta GRB afterglow light curves.

        Called by ``PythonCallbackModel.batch_evaluate_columnar`` and
        :meth:`batch_predict`. Maps CSV/simulation parameters vectorized via
        ``_map_params_vectorized``, runs ``model.vpredict`` in filter-scaled
        chunks (``max(512, 4096 // max(n_bands, 1))``), and interpolates
        observer-frame grids onto visit times in parallel via Rust
        ``interpolate_batch_grids``.

        Parameters
        ----------
        redshifts : array-like of float, shape (N,)
            Source redshifts.
        d_ls : array-like of float, shape (N,)
            Luminosity distances in Mpc.
        peak_mags : array-like of float, shape (N,)
            Unused placeholder for the columnar interface (afterglows compute
            physical fluxes directly from burst and microphysical parameters).
        param_names : sequence of str, length P
            Names of the input parameter columns passed to ``_map_params_vectorized``.
        param_arrays : sequence of array-like of float, length P
            One length-``N`` array per entry in ``param_names``.
        obs_times_flat : array-like of float, shape (M,)
            Concatenated observer-frame MJD observation times (``M = sum(obs_counts)``).
        obs_bands_flat : sequence of str, length M
            Observer-frame filter/band names aligned with ``obs_times_flat``.
        obs_counts : array-like of int, shape (N,)
            Number of observations belonging to each transient.
        t_exps : array-like of float, shape (N,)
            Burst/explosion times in MJD.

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
        param_arrays = [np.asarray(a, dtype=np.float64) for a in param_arrays]

        # Vectorized parameter mapping (no Python loops over N).
        X_all = self._map_params_vectorized(param_names, param_arrays, N)
        X_all["luminosity_distance"] = jnp.array(d_ls, dtype=jnp.float32)
        X_all["redshift"] = jnp.array(redshifts, dtype=jnp.float32)

        # GPU vmap call in chunks to avoid OOM.
        # Scale chunk size by number of filters (6 LSST bands needs smaller chunks).
        CHUNK = max(512, 4096 // max(len(self.reverse_map), 1))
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

        model_times_batch = np.concatenate(time_chunks, axis=0)  # (N, T)
        del time_chunks
        model_mags_np = {filt: np.concatenate(chunks, axis=0)
                         for filt, chunks in mag_chunks.items() if chunks}
        del mag_chunks, X_all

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
