"""Fiesta Type IIb two-component (Shock Cooling + 56Ni/56Co Arnett) model adapter.

Combines Piro, Haynie & Yao (2021, ApJ 909, 209) extended-envelope shock-cooling
emission with a modified Arnett (1982, ApJ 253, 785) 56Ni -> 56Co -> 56Fe diffusion
component including Jeffery (1999) / Valenti et al. (2008) gamma-ray escape
``1 - exp(-(t_0 / t)^2)`` and a stripped-envelope recombination temperature floor
(``temperature_floor = 5000 K``; Nagy & Vinko 2016 ``LC2``; Sarin et al. 2024 ``redback``
``shock_cooling_and_arnett``; Taddia et al. 2018; Khatami & Kasen 2019).
"""

from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

try:
    from fiesta.inference.analytical_models import ShockCoolingModel
    from fiesta.inference.analytical_models.supernova_models import ArnettModel
except ImportError as err:
    ShockCoolingModel = None
    ArnettModel = None
    _FIESTA_IMPORT_ERROR = err

from survey_sim.survey_config import ZTF_BAND_MAP, LSST_BAND_MAP, resolve_band_map

_BAND_TO_FIESTA = LSST_BAND_MAP
_FIESTA_TO_BAND = {v: k for k, v in _BAND_TO_FIESTA.items()}
FIESTA_FILTERS = list(_BAND_TO_FIESTA.values())

_LN10_OVER_2P5 = math.log(10.0) * 0.4


def _widen_analytical_nu_grid(analytical_model, max_one_plus_z: float = 6.0, n_nu: int = 200) -> None:
    """Ensure AnalyticalModel._nus spans rest-frame frequencies up to nu_max * (1 + z_max)."""
    filters_list = getattr(analytical_model, "Filters", None)
    if not filters_list:
        return
    nu_min = min(float(F.nus[0]) for F in filters_list)
    nu_max = max(float(F.nus[-1]) for F in filters_list)
    analytical_model._nus = jnp.logspace(
        jnp.log10(nu_min * 0.90),
        jnp.log10(nu_max * max_one_plus_z),
        n_nu,
    )


class FiestaAnalyticalAdapter:
    """Shared base adapter for single-component analytical fiestaEM/JAX models.

    Parameters
    ----------
    survey : str, optional
        Survey preset name (``"ztf"`` or ``"lsst"``/``"rubin"``; defaults to ``"ztf"``).
    filters : list[str] or None, optional
        Explicit filter names (e.g. ``["ztfg", "ztfr"]``).
    band_map : dict[str, str] or None, optional
        Custom mapping from survey band short name to fiesta filter name.
    max_phase_days : float or None, optional
        Maximum rest-frame phase in days before returning ``99.0`` mag.
    """

    apply_host_extinction = True
    _model_cls = None
    _import_error = None
    _default_params: dict[str, float] = {}

    def __init__(self, survey=None, filters=None, band_map=None, max_phase_days=None):
        """Initialize passband mapping, widen the SED frequency grid, and load the fiestaEM model."""
        if self._model_cls is None:
            raise ImportError(
                f"{type(self).__name__} requires fiesta to be installed. "
                f"Original import error: {self._import_error}"
            )
        self.band_map = resolve_band_map(
            survey=survey, band_map=band_map, filters=filters, default_survey="ztf"
        )
        self.reverse_map = {v: k for k, v in self.band_map.items()}
        fiesta_filters = list(self.band_map.values())
        self.filters = fiesta_filters
        self.model = self._model_cls(filters=fiesta_filters)
        _widen_analytical_nu_grid(self.model)
        self.max_phase_days = (
            float(max_phase_days)
            if max_phase_days is not None
            else float(self.model.times[-1])
        )
        self.min_phase_days = 0.0

    def predict(self, params):
        """Evaluate the analytical model at observation times."""
        raw_obs_times = list(params["_obs_times_mjd"])
        obs_times_mjd = np.asarray(raw_obs_times, dtype=np.float64)
        obs_bands = list(params["_obs_bands"])
        if len(obs_times_mjd) == 0:
            return [], {b: [] for b in set(obs_bands)}
        t_exp = float(params["_t_exp"])
        redshift = float(params["redshift"])
        d_l = float(params.get("luminosity_distance", params.get("d_l", 100.0)))
        obs_rest_days = (obs_times_mjd - t_exp) / (1.0 + redshift)

        fiesta_params = {
            k: jnp.float32(float(params.get(k, default)))
            for k, default in self._default_params.items()
        }
        fiesta_params["luminosity_distance"] = jnp.float32(d_l)
        fiesta_params["redshift"] = jnp.float32(redshift)

        model_times, model_mags = self.model.predict(fiesta_params)
        model_times = np.asarray(model_times, dtype=np.float64)

        result_mags = {}
        for fiesta_filt, short_band in self.reverse_map.items():
            if fiesta_filt in model_mags:
                grid_m = np.asarray(model_mags[fiesta_filt], dtype=np.float64)
                interp_all = np.interp(obs_rest_days, model_times, grid_m, left=99.0, right=99.0)
                interp_all = np.where((obs_rest_days <= 0.0) | (obs_rest_days > self.max_phase_days), 99.0, interp_all)
                result_mags[short_band] = interp_all.tolist()

        for band in set(obs_bands):
            if band not in result_mags:
                result_mags[band] = [99.0] * len(obs_times_mjd)

        return [float(t) for t in raw_obs_times], result_mags


if ArnettModel is not None:
    class _ModifiedArnettWithFloor(ArnettModel):
        """Modified Arnett (1982) 56Ni/56Co model with gamma-ray escape and T_floor."""

        def __init__(self, filters, times, temperature_floor: float | None = 5000.0):
            super().__init__(filters, times=times, modified=True)
            self.temperature_floor = temperature_floor
            _widen_analytical_nu_grid(self)
else:
    _ModifiedArnettWithFloor = None


def _combine_ab_magnitudes(mag_a: np.ndarray, mag_b: np.ndarray) -> np.ndarray:
    """Add two AB magnitude arrays in linear flux space safely across sentinel values."""
    a_valid = np.isfinite(mag_a) & (mag_a < 90.0)
    b_valid = np.isfinite(mag_b) & (mag_b < 90.0)
    out = np.full_like(mag_a, 99.0, dtype=np.float64)
    only_a = a_valid & ~b_valid
    only_b = b_valid & ~a_valid
    both = a_valid & b_valid
    out[only_a] = mag_a[only_a]
    out[only_b] = mag_b[only_b]
    if np.any(both):
        # -2.5 * log10(10^(-0.4 m_a) + 10^(-0.4 m_b))
        ln_f_a = -_LN10_OVER_2P5 * mag_a[both]
        ln_f_b = -_LN10_OVER_2P5 * mag_b[both]
        out[both] = -np.logaddexp(ln_f_a, ln_f_b) / _LN10_OVER_2P5
    return out


class FiestaShockCoolingModel:
    """Type IIb supernova light-curve adapter (Piro 2021 shock cooling + Arnett 56Ni/56Co).

    Parameters
    ----------
    survey : str, optional
        Survey identifier (e.g. ``"ztf"`` or ``"lsst"``/``"rubin"``). Defaults to ``"ztf"``.
    filters : list[str] or None
        List of filter names (e.g. ``["ztfg", "ztfr"]``).
    band_map : dict[str, str] or None
        Custom mapping from short band name to fiesta filter name.
    include_ni56 : bool, optional
        Whether to sum the radioactively powered 56Ni/56Co core diffusion peak with the
        early shock-cooling envelope component. Defaults to ``True``.
    temperature_floor : float or None, optional
        Photospheric recombination temperature floor (K) applied to the Arnett 56Ni/56Co
        component (default ``5000.0`` K).
    t_min_days : float, optional
        Minimum rest-frame grid phase in days (default ``0.005`` d ~ 7.2 min).
    t_max_days : float, optional
        Maximum rest-frame grid phase in days (default ``60.0`` d).
    n_grid : int, optional
        Number of log-spaced rest-frame time grid points (default ``240``).
    """

    DEFAULT_LOG10_MNI = math.log10(0.09)
    DEFAULT_TAU_M = 14.5
    DEFAULT_V_PHOT = 0.90
    DEFAULT_T0_GAMMA = 35.0

    def __init__(
        self,
        survey="ztf",
        filters=None,
        band_map=None,
        include_ni56: bool = True,
        temperature_floor: float | None = 5000.0,
        t_min_days: float = 0.005,
        t_max_days: float = 60.0,
        n_grid: int = 240,
    ):
        """Initialize shock-cooling + Arnett 56Ni/56Co models across the configured passbands."""
        if ShockCoolingModel is None or ArnettModel is None:
            raise ImportError(
                "FiestaShockCoolingModel requires fiesta to be installed. "
                f"Original import error: {_FIESTA_IMPORT_ERROR}"
            )
        self.band_map = resolve_band_map(
            survey=survey, band_map=band_map, filters=filters, default_survey="ztf"
        )
        self.reverse_map = {v: k for k, v in self.band_map.items()}
        fiesta_filters = list(self.band_map.values())
        self.filters = fiesta_filters
        self.include_ni56 = bool(include_ni56)
        self.temperature_floor = temperature_floor
        self.t_min_days = float(t_min_days)
        self.t_max_days = float(t_max_days)
        self.max_phase_days = float(t_max_days)

        self.times_grid = jnp.geomspace(self.t_min_days, self.t_max_days, int(n_grid))
        self.model = ShockCoolingModel(filters=fiesta_filters, times=self.times_grid)
        _widen_analytical_nu_grid(self.model)
        self._vmap_sc = jax.jit(jax.vmap(self.model.predict))

        if self.include_ni56:
            self.arnett_model = _ModifiedArnettWithFloor(
                filters=fiesta_filters,
                times=self.times_grid,
                temperature_floor=self.temperature_floor,
            )
            self._vmap_arnett = jax.jit(jax.vmap(self.arnett_model.predict))
        else:
            self.arnett_model = None
            self._vmap_arnett = None

    @classmethod
    def _extract_ni56_params(cls, params: dict) -> tuple[float, float, float, float]:
        if "log10_mni" in params:
            log10_mni = float(params["log10_mni"])
        elif "m_ni" in params:
            log10_mni = math.log10(max(float(params["m_ni"]), 1e-8))
        else:
            log10_mni = cls.DEFAULT_LOG10_MNI
        tau_m = float(params.get("tau_m", cls.DEFAULT_TAU_M))
        v_phot = float(params.get("v_phot", cls.DEFAULT_V_PHOT))
        t0_gamma = float(params.get("t_0", cls.DEFAULT_T0_GAMMA))
        return log10_mni, tau_m, v_phot, t0_gamma

    def predict(self, params):
        """Evaluate the SN IIb light-curve model at observation times."""
        raw_obs_times = list(params["_obs_times_mjd"])
        obs_times_mjd = np.asarray(raw_obs_times, dtype=np.float64)
        obs_bands = list(params["_obs_bands"])
        t_exp = float(params["_t_exp"])
        redshift = float(params["redshift"])
        d_l = float(params["luminosity_distance"])

        if len(obs_times_mjd) == 0:
            return [], {b: [] for b in set(obs_bands)}

        log10_menv = float(params.get("log10_Menv", -1.0))
        log10_renv = float(params.get("log10_Renv", 2.0))
        log10_ee = float(params.get("log10_Ee", 51.0))

        obs_rest_days = (obs_times_mjd - t_exp) / (1.0 + redshift)

        sc_params = {
            "log10_Menv": jnp.float32(log10_menv),
            "log10_Renv": jnp.float32(log10_renv),
            "log10_Ee": jnp.float32(log10_ee),
            "luminosity_distance": jnp.float32(d_l),
            "redshift": jnp.float32(redshift),
        }
        model_times, sc_mags = self.model.predict(sc_params)
        model_times_np = np.asarray(model_times, dtype=np.float64)

        ni_mags = None
        if self.include_ni56 and self.arnett_model is not None:
            log10_mni, tau_m, v_phot, t0_gamma = self._extract_ni56_params(params)
            ni_params = {
                "tau_m": jnp.float32(tau_m),
                "log10_mni": jnp.float32(log10_mni),
                "v_phot": jnp.float32(v_phot),
                "t_0": jnp.float32(t0_gamma),
                "luminosity_distance": jnp.float32(d_l),
                "redshift": jnp.float32(redshift),
            }
            _, ni_mags = self.arnett_model.predict(ni_params)

        in_window = (obs_rest_days > 0.0) & (obs_rest_days <= self.t_max_days)
        clamped_rest = np.clip(obs_rest_days, model_times_np[0], model_times_np[-1])

        result_mags = {}
        for fiesta_filt, short_band in self.reverse_map.items():
            if fiesta_filt in sc_mags:
                grid_sc = np.asarray(sc_mags[fiesta_filt], dtype=np.float64)
                if ni_mags is not None and fiesta_filt in ni_mags:
                    grid_ni = np.asarray(ni_mags[fiesta_filt], dtype=np.float64)
                    grid_tot = _combine_ab_magnitudes(grid_sc, grid_ni)
                else:
                    grid_tot = np.where(np.isfinite(grid_sc) & (grid_sc < 90.0), grid_sc, 99.0)
                interp_all = np.interp(clamped_rest, model_times_np, grid_tot)
                # For 0 < t_rest < t_min_days (~7 min), extrapolate linearly from first grid node
                # rather than dropping early post-explosion epochs to 99.0; mask <= 0 and > t_max_days.
                interp_all = np.where(in_window & np.isfinite(interp_all), interp_all, 99.0)
                result_mags[short_band] = interp_all.tolist()

        for band in set(obs_bands):
            if band not in result_mags:
                result_mags[band] = [99.0] * len(obs_times_mjd)

        return [float(t) for t in raw_obs_times], result_mags

    def batch_predict(self, params_list):
        """Vectorized batch evaluation across multiple SN IIb instances via JAX vmap."""
        n = len(params_list)
        if n == 0:
            return []

        sc_batch = {
            "log10_Menv": jnp.array([float(p.get("log10_Menv", -1.0)) for p in params_list], dtype=jnp.float32),
            "log10_Renv": jnp.array([float(p.get("log10_Renv", 2.0)) for p in params_list], dtype=jnp.float32),
            "log10_Ee": jnp.array([float(p.get("log10_Ee", 51.0)) for p in params_list], dtype=jnp.float32),
            "luminosity_distance": jnp.array([float(p["luminosity_distance"]) for p in params_list], dtype=jnp.float32),
            "redshift": jnp.array([float(p["redshift"]) for p in params_list], dtype=jnp.float32),
        }
        t_batch, sc_mags_batch = self._vmap_sc(sc_batch)
        model_times_np = np.asarray(t_batch[0], dtype=np.float64)
        sc_np = {f: np.asarray(arr, dtype=np.float64) for f, arr in sc_mags_batch.items()}

        ni_np = None
        if self.include_ni56 and self._vmap_arnett is not None:
            ni_extracted = [self._extract_ni56_params(p) for p in params_list]
            ni_batch = {
                "log10_mni": jnp.array([r[0] for r in ni_extracted], dtype=jnp.float32),
                "tau_m": jnp.array([r[1] for r in ni_extracted], dtype=jnp.float32),
                "v_phot": jnp.array([r[2] for r in ni_extracted], dtype=jnp.float32),
                "t_0": jnp.array([r[3] for r in ni_extracted], dtype=jnp.float32),
                "luminosity_distance": sc_batch["luminosity_distance"],
                "redshift": sc_batch["redshift"],
            }
            _, ni_mags_batch = self._vmap_arnett(ni_batch)
            ni_np = {f: np.asarray(arr, dtype=np.float64) for f, arr in ni_mags_batch.items()}

        grid_by_band = {}
        for fiesta_filt, short_band in self.reverse_map.items():
            if fiesta_filt in sc_np:
                if ni_np is not None and fiesta_filt in ni_np:
                    grid_by_band[short_band] = _combine_ab_magnitudes(sc_np[fiesta_filt], ni_np[fiesta_filt])
                else:
                    g = sc_np[fiesta_filt]
                    grid_by_band[short_band] = np.where(np.isfinite(g) & (g < 90.0), g, 99.0)

        results = []
        t_lo, t_hi = model_times_np[0], model_times_np[-1]
        for idx, p in enumerate(params_list):
            raw_obs_times = list(p["_obs_times_mjd"])
            obs_times_mjd = np.asarray(raw_obs_times, dtype=np.float64)
            obs_bands = list(p["_obs_bands"])
            if len(obs_times_mjd) == 0:
                results.append(([], {b: [] for b in set(obs_bands)}))
                continue
            t_exp = float(p["_t_exp"])
            z = float(p["redshift"])
            obs_rest = (obs_times_mjd - t_exp) / (1.0 + z)
            in_win = (obs_rest > 0.0) & (obs_rest <= self.t_max_days)
            clamped = np.clip(obs_rest, t_lo, t_hi)

            res_mags = {}
            for short_band, grid_2d in grid_by_band.items():
                interp = np.interp(clamped, model_times_np, grid_2d[idx])
                interp = np.where(in_win & np.isfinite(interp), interp, 99.0)
                res_mags[short_band] = interp.tolist()
            for band in set(obs_bands):
                if band not in res_mags:
                    res_mags[band] = [99.0] * len(obs_times_mjd)
            results.append(([float(t) for t in raw_obs_times], res_mags))
        return results
