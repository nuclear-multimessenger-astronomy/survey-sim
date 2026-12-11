"""Relativistic shocked cocoon model adapter for survey-sim.

Wraps fiestaEM's ShockedCocoonModel to produce per-band apparent magnitudes
interpolated to actual survey observation times.
"""

import jax.numpy as jnp  # noqa: F401
import numpy as np  # noqa: F401

try:
    from fiesta.inference.analytical_models import ShockedCocoonModel
    _FIESTA_IMPORT_ERROR = None
except ImportError as err:
    ShockedCocoonModel = None
    _FIESTA_IMPORT_ERROR = err

from survey_sim.fiesta_shock_cooling_model import FiestaAnalyticalAdapter
from survey_sim.survey_config import ZTF_BAND_MAP, LSST_BAND_MAP  # noqa: F401

_BAND_TO_FIESTA = LSST_BAND_MAP
_FIESTA_TO_BAND = {v: k for k, v in _BAND_TO_FIESTA.items()}
FIESTA_FILTERS = list(_BAND_TO_FIESTA.values())


class FiestaCocoonModel(FiestaAnalyticalAdapter):
    """Relativistic shocked cocoon light-curve adapter wrapping fiestaEM ``ShockedCocoonModel``.

    Models emission from a relativistic jet cocoon breaking out of merger/stellar ejecta
    (`Nakar & Piran 2017 <https://ui.adsabs.harvard.edu/abs/2017ApJ...834...28N/abstract>`_;
    `Gottlieb et al. 2018 <https://ui.adsabs.harvard.edu/abs/2018MNRAS.473..576G/abstract>`_).

    Parameters
    ----------
    survey : str, optional
        Survey preset (``"ztf"`` or ``"lsst"``/``"rubin"``; defaults to ``"ztf"``).
    filters : list[str] or None, optional
        Explicit fiesta filter list (e.g. ``["ztfg", "ztfr"]``).
    band_map : dict[str, str] or None, optional
        Custom ``{band: fiesta_filter}`` mapping.
    max_phase_days : float or None, optional
        Maximum rest-frame phase (days) before returning ``99.0`` mag.
    """

    _model_cls = ShockedCocoonModel
    _import_error = _FIESTA_IMPORT_ERROR
    _default_params = {
        "log10_mej": -2.0,
        "log10_vej": -0.5,
        "eta": 1.5,
        "log10_tshock": 2.2,
        "shocked_fraction": 0.15,
        "cos_theta_cocoon": 0.85,
        "log10_kappa": -0.47,
    }
