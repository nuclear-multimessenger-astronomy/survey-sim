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
    """Dense CSM interaction light-curve model adapter wrapping fiestaEM ``CSMInteractionModel``."""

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
