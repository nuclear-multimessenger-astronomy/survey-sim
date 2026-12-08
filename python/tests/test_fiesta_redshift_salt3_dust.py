"""Scientific regression tests for Fiesta FluxModel single-(1+z) interpolation,
SALT3 Tripp stretch sign / high-z grid / UV floor masking, CSM r0 units,
resolve_band_map filter precedence, and Galactic + rest-frame host dust."""

import sys
import types
from unittest.mock import patch
import numpy as np
import pytest

from survey_sim import (
    SurveyStore,
    KilonovaPopulation,
    SupernovaIaPopulation,
    DetectionCriteria,
    SimulationPipeline,
    resolve_band_map,
)
from survey_sim.fiesta_csm_model import FiestaCsmModel


def test_resolve_band_map_filter_precedence_and_subsets():
    # Explicit prefixed filters override default_survey="ztf"
    assert resolve_band_map(filters=["lsstg", "lsstr"]) == {"g": "lsstg", "r": "lsstr"}
    assert resolve_band_map(survey="ztf", filters=["lsstg", "lsstr"]) == {
        "g": "lsstg",
        "r": "lsstr",
    }
    # Short filter subsets inherit the active survey prefix
    assert resolve_band_map(survey="lsst", filters=["u", "g", "r"]) == {
        "u": "lsstu",
        "g": "lsstg",
        "r": "lsstr",
    }
    assert resolve_band_map(filters=["ztfg", "ztfr"]) == {"g": "ztfg", "r": "ztfr"}


def test_fiesta_kn_and_afterglow_single_1pz_dilation_and_missing_band_fill():
    from survey_sim.fiesta_model import FiestaKNModel
    from survey_sim.fiesta_afterglow_model import FiestaAfterglowModel

    rest_grid = np.linspace(0.1, 20.0, 200)

    class _MockFluxModel:
        def __init__(self, name, filters):
            self.name = name
            self.filters = list(filters)
            self.parameter_names = ["p0"]
            self.parameter_distributions = {"p0": (-5.0, 5.0)}

        def predict(self, x):
            z = float(x["redshift"])
            t_obs = rest_grid * (1.0 + z)
            # Rest-frame peak at t_rest = 2.0 d => observer-frame peak at 2.0 * (1 + z)
            mag = 20.0 + (rest_grid - 2.0) ** 2
            return t_obs, {f: mag for f in self.filters}

        def vpredict(self, X):
            zs = np.asarray(X["redshift"], dtype=np.float64)
            t_obs = zs[:, None] * 0.0 + rest_grid[None, :] * (1.0 + zs[:, None])
            mag = np.broadcast_to((20.0 + (rest_grid - 2.0) ** 2)[None, :], t_obs.shape)
            return t_obs, {f: mag.copy() for f in self.filters}

    z = 0.5
    t_exp = 60000.0
    # True observer-frame peak is at t_exp + 2.0 * (1 + 0.5) = 60003.0 (NOT 60004.5!)
    obs_mjd = [60001.5, 60003.0, 60004.5, 60032.0]  # 60032 is 21.33 rest d (< 25 d, > 25/1.5 d!)
    obs_bands = ["g", "r", "u", "g"]

    with patch("survey_sim.fiesta_model.FluxModel", _MockFluxModel):
        kn = FiestaKNModel(filters=["lsstg", "lsstr"], max_phase_days=25.0)
        assert kn.band_map == {"g": "lsstg", "r": "lsstr"}

        p = {
            "p0": 0.0,
            "luminosity_distance": 2000.0,
            "redshift": z,
            "_obs_times_mjd": obs_mjd,
            "_obs_bands": obs_bands,
            "_t_exp": t_exp,
        }
        _, mags_single = kn.predict(p)
        _, mags_batch = kn.batch_predict([p])[0]
        _, mags_col, _ = kn.batch_evaluate_arrays(
            [z],
            [2000.0],
            [-16.0],
            ["p0"],
            [[0.0]],
            obs_mjd,
            obs_bands,
            [len(obs_mjd)],
            [t_exp],
        )

        # Peak must sit at 60003.0 (index 1, mag == 20.0), not 60004.5 (index 2, mag == 21.0)
        assert abs(mags_single["g"][1] - 20.0) < 1e-3
        assert mags_single["g"][2] > 20.9
        # At 60032.0 (32 obs days <= 25 * 1.5 = 37.5 obs days; grid ends at 20 * 1.5 = 30.0 obs days -> 99.0)
        assert mags_single["g"][3] == 99.0
        # Missing band 'u' filled with 99.0 in ALL paths including columnar batch_evaluate_arrays
        assert mags_col["u"] == [99.0, 99.0, 99.0, 99.0]
        np.testing.assert_allclose(mags_single["g"], mags_batch["g"], atol=1e-6)
        np.testing.assert_allclose(mags_single["g"], mags_col["g"], atol=1e-6)

    with patch("survey_sim.fiesta_afterglow_model.FluxModel", _MockFluxModel):
        ag = FiestaAfterglowModel(filters=["lsstg", "lsstr"], max_phase_days=25.0)
        ag_p = {
            "Eiso": 1e52,
            "Gamma_0": 100.0,
            "theta_v": 0.1,
            "logthc": -1.0,
            "logn0": -1.0,
            "logepse": -1.0,
            "logepsB": -2.0,
            "p": 2.3,
            "luminosity_distance": 2000.0,
            "redshift": z,
            "_obs_times_mjd": obs_mjd[:3],
            "_obs_bands": ["g", "r", "u"],
            "_t_exp": t_exp,
        }
        _, ag_single = ag.predict(ag_p)
        _, ag_col, _ = ag.batch_evaluate_arrays(
            [z],
            [2000.0],
            [-20.0],
            ["Eiso", "Gamma_0", "theta_v", "logthc", "logn0", "logepse", "logepsB", "p"],
            [[1e52], [100.0], [0.1], [-1.0], [-1.0], [-1.0], [-2.0], [2.3]],
            obs_mjd[:3],
            ["g", "r", "u"],
            [3],
            [t_exp],
        )
        assert abs(ag_single["g"][1] - 20.0) < 1e-3
        assert ag_col["u"] == [99.0, 99.0, 99.0]
        np.testing.assert_allclose(ag_single["g"], ag_col["g"], atol=1e-6)


def test_salt3_tripp_stretch_sign_high_z_grid_filter_prefixes_and_uv_floor():
    from survey_sim import salt3_model as sm

    # 1. Tripp (1998) / Kenworthy+2021 sign: broader x1 = +2.0 must be brighter than x1 = -2.0
    log10_x0_broad = sm.FiestaSALT3Model._compute_log10_x0(
        {"peak_abs_mag": -19.3}, d_l_mpc=500.0, x1=2.0, c=0.0
    )
    log10_x0_narrow = sm.FiestaSALT3Model._compute_log10_x0(
        {"peak_abs_mag": -19.3}, d_l_mpc=500.0, x1=-2.0, c=0.0
    )
    assert abs((log10_x0_broad - log10_x0_narrow) - (0.56 / 2.5)) < 1e-10

    # 2. Controlled mock SALT3Model matching fiesta.inference.analytical_models.salt3_models.SALT3Model
    #    contract (times = observer-frame days, rest_phase = times / (1 + redshift), 75.0 mag UV floor).
    class _MockSALT3Backend:
        def __init__(self, filters, times, redshift=0.0):
            self.filters = list(filters)
            self.times = np.asarray(times, dtype=np.float64)
            self.redshift = float(redshift)

        def predict(self, x):
            import jax.numpy as jnp

            t_obs = jnp.asarray(self.times)
            rest_phase = t_obs / (1.0 + self.redshift)
            m_peak = -2.5 * x["log10_x0"] + 10.682
            parabola = m_peak + 0.01 * (rest_phase - x["t0"]) ** 2
            out = {}
            for f in self.filters:
                if f.endswith("u"):
                    # Simulate SALT3 zero-flux UV floor (75.0 mag) before -12 d and after +25 d
                    out[f] = jnp.where((rest_phase < -12.0) | (rest_phase > 25.0), 75.0, parabola + 0.8)
                else:
                    out[f] = parabola
            return t_obs, out

    fake_salt3_mod = types.SimpleNamespace(SALT3Model=_MockSALT3Backend)
    with patch.object(sm, "_ensure_bandpass_registered", lambda _name: None), patch.dict(
        sys.modules,
        {"fiesta.inference.analytical_models.salt3_models": fake_salt3_mod},
    ):
        # Prefixed filters=['ztfg', 'ztfr'] must not KeyError
        m_ztf = sm.FiestaSALT3Model(filters=["ztfg", "ztfr"])
        assert m_ztf.survey_filters == ["g", "r"]
        assert m_ztf.salt3_filters == ["ztfg", "ztfr"]
        assert m_ztf.apply_host_extinction is False

        # Subset short filters=['u', 'g', 'r'] under survey='lsst'
        m_lsst = sm.FiestaSALT3Model(survey="lsst", filters=["u", "g", "r"])
        assert m_lsst.salt3_filters == ["lsstu", "lsstg", "lsstr"]

        # At z = 0.45 (> 0.18!), 1 rest day after explosion is rest phase -16 d = -23.2 obs days.
        # Previously clipped because unscaled [-20, 50] grid stopped at -20 obs days!
        z = 0.45
        t_exp = 60000.0
        obs_mjd = [
            t_exp + 1.0 * (1.0 + z),   # rest phase -16 d: g/r active, u on 75.0 UV floor -> 99.0
            t_exp + 17.0 * (1.0 + z),  # rest phase 0 d (B-band peak!)
        ]
        p_broad = {
            "x1": 2.0,
            "c": 0.0,
            "peak_abs_mag": -19.3,
            "luminosity_distance": 2500.0,
            "redshift": z,
            "_obs_times_mjd": obs_mjd,
            "_obs_bands": ["u", "g", "r"],
            "_t_exp": t_exp,
        }
        p_narrow = dict(p_broad, x1=-2.0)

        _, mags_b_single = m_lsst.predict(p_broad)
        _, mags_n_single = m_lsst.predict(p_narrow)
        batch_out = m_lsst.batch_predict([p_broad, p_narrow])
        _, mags_col, _ = m_lsst.batch_evaluate_arrays(
            [z, z],
            [2500.0, 2500.0],
            [-19.3, -19.3],
            ["x1", "c"],
            [[2.0, -2.0], [0.0, 0.0]],
            obs_mjd + obs_mjd,
            ["u", "g", "r", "u", "g", "r"][:4],
            [2, 2],
            [t_exp, t_exp],
        )

        # Early rise at z = 0.45 is NOT clipped in g/r (< 30 mag)
        assert mags_b_single["r"][0] < 30.0
        # UV floor (75.0 mag) at rest phase -16 d is masked cleanly to 99.0, while peak is < 30 mag
        assert mags_b_single["u"][0] == 99.0
        assert mags_b_single["u"][1] < 30.0
        # Stretch sign consistency across all 3 evaluation methods: x1=+2 is 0.56 mag brighter than x1=-2
        assert abs((mags_n_single["r"][1] - mags_b_single["r"][1]) - 0.56) < 1e-4
        assert abs((batch_out[1][1]["r"][1] - batch_out[0][1]["r"][1]) - 0.56) < 1e-4
        assert abs((mags_col["r"][3] - mags_col["r"][1]) - 0.56) < 1e-4


def test_fiesta_csm_default_log10_r0_is_10_au():
    csm = FiestaCsmModel(survey="ztf")
    t_exp = 60000.0
    _, mags = csm.predict(
        {
            "_obs_times_mjd": [t_exp + 5.0, t_exp + 15.0],
            "_obs_bands": ["g", "r"],
            "_t_exp": t_exp,
            "redshift": 0.02,
            "luminosity_distance": 90.0,
        }
    )
    assert mags["r"][0] < 24.0
    assert mags["r"][1] < 24.0


def test_sky_dependent_mw_and_rest_frame_host_extinction_on_python_callbacks():
    class _ConstMagModel:
        max_phase_days = 30.0
        apply_host_extinction = True

        def __init__(self, apply_host=True):
            self.apply_host_extinction = apply_host

        def predict(self, params):
            t = list(params["_obs_times_mjd"])
            return t, {"g": [18.0] * len(t)}

    # Build a 2-pointing survey: one at the Galactic Center (high A_V), one at the NGP (low A_V).
    # Run high-rate simulation in tiny FoVs around each pointing to verify sky-dependent MW extinction.
    def _survey_at(ra_deg, dec_deg, fov_deg=5.0):
        mjds = np.linspace(60000.0, 60020.0, 25, dtype=np.float64)
        return SurveyStore.from_arrays(
            mjds,
            np.full_like(mjds, ra_deg),
            np.full_like(mjds, dec_deg),
            np.full_like(mjds, 21.5),
            ["g"] * len(mjds),
            fov_radius_deg=fov_deg,
        )

    det = DetectionCriteria(min_detections=2, min_bands=1, min_per_band=2, snr_threshold=5.0)
    # At z_max=0.08, intrinsic 18.0 mag is easily detected at NGP (A_g < 0.15 -> ~18.1 mag < 21.5),
    # whereas toward the Galactic Center (fov=0.5 deg -> A_V > 10 -> A_g > 13 -> > 31 mag > 21.5) it is extinguished!
    pop_ngp = SupernovaIaPopulation(rate=1000.0, z_max=0.08, peak_abs_mag=-19.3)
    res_ngp = SimulationPipeline(
        _survey_at(192.85948, 27.12825, fov_deg=5.0),
        [pop_ngp],
        {"SNIa": _ConstMagModel(apply_host=False)},
        det,
        n_transients=2000,
        seed=123,
    ).run()

    res_gc = SimulationPipeline(
        _survey_at(266.40500, -28.93617, fov_deg=0.8),
        [SupernovaIaPopulation(rate=1000.0, z_max=0.08, peak_abs_mag=-19.3)],
        {"SNIa": _ConstMagModel(apply_host=False)},
        det,
        n_transients=15000,
        seed=123,
    ).run()

    assert res_ngp.n_detected > 0
    assert res_gc.n_detected == 0, f"Galactic Center dust failed to extinguish 18 mag sources: {res_gc.n_detected}"


def test_kilonova_populations_default_zero_host_dust():
    from survey_sim import (
        Bu2026KilonovaPopulation,
        FixedBu2026KilonovaPopulation,
        FixedMetzgerKilonovaPopulation,
    )

    class _ZeroCheckModel:
        max_phase_days = 10.0
        apply_host_extinction = True

        def predict(self, params):
            t = list(params["_obs_times_mjd"])
            return t, {"g": [16.0] * len(t)}

    mjds = np.linspace(60000.0, 60010.0, 10, dtype=np.float64)
    survey = SurveyStore.from_arrays(
        mjds,
        np.full_like(mjds, 192.86),
        np.full_like(mjds, 27.13),
        np.full_like(mjds, 22.0),
        ["g"] * len(mjds),
        fov_radius_deg=180.0,
    )
    det = DetectionCriteria(min_detections=1, min_bands=1, min_per_band=1, snr_threshold=5.0)
    pops = [
        KilonovaPopulation(rate=1000.0, z_max=0.05),
        FixedMetzgerKilonovaPopulation(0.04, 0.2, 1.0, rate=1000.0, z_max=0.05),
        Bu2026KilonovaPopulation(rate=1000.0, z_max=0.05),
        FixedBu2026KilonovaPopulation(-2.0, 0.2, 0.25, -1.5, 0.1, 0.3, rate=1000.0, z_max=0.05),
    ]
    for pop in pops:
        res = SimulationPipeline(
            survey, [pop], {"Kilonova": _ZeroCheckModel()}, det, n_transients=200, seed=7
        ).run()
        srcs = res.sources()
        assert len(srcs) > 0
        assert all(src.host_extinction_av == 0.0 for src in srcs)
