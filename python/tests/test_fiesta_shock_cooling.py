"""Unit and physics validation tests for FiestaShockCoolingModel (two-component SN IIb)."""

import math
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

fiesta = pytest.importorskip("fiesta")
from survey_sim.fiesta_shock_cooling_model import FiestaShockCoolingModel


def _sn2016gkg_params(t_exp: float = 60000.0, z: float = 0.03, d_l: float = 136.0):
    rest_grid = np.array([0.01, 0.2, 1.0, 3.4, 3.6, 5.0, 12.0, 17.0, 28.0, 40.0, 55.0])
    obs_times = (t_exp + rest_grid * (1.0 + z)).tolist()
    return rest_grid, {
        "log10_Menv": math.log10(0.05),
        "log10_Renv": math.log10(180.0),
        "log10_Ee": 51.0,
        "log10_mni": math.log10(0.09),
        "tau_m": 14.5,
        "v_phot": 0.90,
        "t_0": 35.0,
        "redshift": z,
        "luminosity_distance": d_l,
        "_t_exp": t_exp,
        "_obs_times_mjd": obs_times,
        "_obs_bands": ["r"] * len(obs_times),
    }


def test_two_component_sn_iib_no_3p5d_cliff_and_ni56_rebrightening():
    model_2comp = FiestaShockCoolingModel(survey="ztf", include_ni56=True)
    model_sc_only = FiestaShockCoolingModel(survey="ztf", include_ni56=False)
    assert model_2comp.max_phase_days == 60.0

    rest_grid, params = _sn2016gkg_params()
    _, mags_2c = model_2comp.predict(params)
    _, mags_sc = model_sc_only.predict(params)

    r_2c = np.asarray(mags_2c["r"])
    g_2c = np.asarray(mags_2c["g"])
    r_sc = np.asarray(mags_sc["r"])

    # 1. All post-explosion epochs in [0.01, 55.0] d must be valid (< 30 mag) in two-component mode,
    # and SC-only mode must evaluate continuously past the former 3.5 d grid cutoff (at 3.6 d) before
    # the thin 0.05 Msun envelope becomes optically transparent.
    assert np.all(np.isfinite(r_2c)) and np.all(r_2c < 30.0)
    assert np.all(np.isfinite(r_sc)) and np.all(r_sc[:5] < 35.0)
    assert abs(r_2c[3] - r_2c[4]) < 0.35, "Must vary smoothly across 3.5 d boundary"

    # 2. Early shock-cooling peak (t = 1.0 d) followed by minimum near 5 d and 56Ni second peak at ~17 d.
    idx_1d = int(np.where(rest_grid == 1.0)[0][0])
    idx_5d = int(np.where(rest_grid == 5.0)[0][0])
    idx_17d = int(np.where(rest_grid == 17.0)[0][0])
    idx_40d = int(np.where(rest_grid == 40.0)[0][0])

    assert r_2c[idx_5d] > r_2c[idx_1d] + 0.3, "Shock cooling must fade between 1 d and 5 d"
    assert r_2c[idx_17d] < r_2c[idx_5d] - 0.5, "56Ni component must re-brighten to day ~17 main peak"
    assert r_2c[idx_17d] < r_sc[idx_17d] - 2.0, "Two-component day-17 peak must exceed SC-only tail"

    # 3. 5000 K recombination temperature floor keeps late-time g - r color physical (~0.5 - 1.1 mag at 40 d).
    gr_40d = float(g_2c[idx_40d] - r_2c[idx_40d])
    assert 0.35 <= gr_40d <= 1.15, f"Unphysical post-maximum g - r color at 40 d: {gr_40d:.3f}"


def test_two_component_sn_iib_pre_and_post_window_sentinels_and_batch_parity():
    model = FiestaShockCoolingModel(survey="lsst", include_ni56=True)
    _, p1 = _sn2016gkg_params(t_exp=60000.0, z=0.25, d_l=1300.0)
    p1["_obs_times_mjd"] = [
        59998.0,  # pre-explosion -> 99.0
        60000.0,  # t = t_exp -> 99.0
        60000.0 + 1.5 * 1.25,
        60000.0 + 18.0 * 1.25,
        60000.0 + 65.0 * 1.25,  # > 60 d rest -> 99.0
    ]
    p1["_obs_bands"] = ["u", "g", "r", "i", "z"]

    _, p2 = _sn2016gkg_params(t_exp=60100.0, z=0.45, d_l=2580.0)
    p2["log10_mni"] = math.log10(0.05)
    p2["tau_m"] = 18.0

    _, single_1 = model.predict(p1)
    _, single_2 = model.predict(p2)
    batch_res = model.batch_predict([p1, p2])

    assert single_1["r"][0] == 99.0 and single_1["r"][1] == 99.0 and single_1["r"][4] == 99.0
    assert single_1["u"][2] < 35.0 and single_1["r"][3] < 35.0

    for band in ["u", "g", "r", "i", "z", "y"]:
        np.testing.assert_allclose(batch_res[0][1][band], single_1[band], rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(batch_res[1][1][band], single_2[band], rtol=1e-5, atol=1e-4)
