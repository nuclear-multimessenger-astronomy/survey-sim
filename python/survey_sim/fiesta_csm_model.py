"""Dense CSM interaction model adapter for survey-sim.

Wraps fiestaEM's CSMInteractionModel to produce per-band apparent magnitudes
interpolated to actual survey observation times.
"""

import jax.numpy as jnp  # noqa: F401
import numpy as np  # noqa: F401

try:
    from fiesta.inference.analytical_models import CSMInteractionModel
    _FIESTA_IMPORT_ERROR = None
except ImportError as err:
    CSMInteractionModel = None
    _FIESTA_IMPORT_ERROR = err

from survey_sim.fiesta_shock_cooling_model import FiestaAnalyticalAdapter
from survey_sim.survey_config import ZTF_BAND_MAP, LSST_BAND_MAP  # noqa: F401

_BAND_TO_FIESTA = LSST_BAND_MAP
_FIESTA_TO_BAND = {v: k for k, v in _BAND_TO_FIESTA.items()}
FIESTA_FILTERS = list(_BAND_TO_FIESTA.values())


class FiestaCsmModel(FiestaAnalyticalAdapter):
    """Dense circumstellar interaction (CSM) light-curve adapter wrapping fiestaEM ``CSMInteractionModel``.

    Models shock kinetic conversion in dense wind/shell CSM
    (`Chatzopoulos et al. 2012 <https://ui.adsabs.harvard.edu/abs/2012ApJ...746..121C/abstract>`_).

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

    _model_cls = CSMInteractionModel
    _import_error = _FIESTA_IMPORT_ERROR
    _default_params = {
        "log10_mej": 0.5,
        "log10_csm_mass": -0.5,
        "log10_vej": 3.8,
        "eta": 1.5,
        "log10_rho": -12.0,
        "log10_kappa": -0.47,
        "log10_r0": 1.0,
    }
