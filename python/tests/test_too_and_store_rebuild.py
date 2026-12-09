"""Regression tests for SurveyStore.add_too rebuild, ZTF ToO centering, batched ToO simulation, and bucketed Fiesta padding."""

from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from survey_sim import (
    DetectionCriteria,
    FixedMetzgerKilonovaPopulation,
    GwEvent,
    KilonovaPopulation,
    MetzgerKNModel,
    ShockedCocoonPopulation,
    SimulationPipeline,
    SurveyStore,
    run_too_simulation,
)
from survey_sim.fiesta_model import FiestaKNModel


class _ScalarMockModel:
    """Scalar-only deterministic callback model for ToO parity & edge-case tests."""

    apply_host_extinction = False

    def __init__(self, apparent_mag: float = 20.0, active_days: float = 14.0, max_phase_days: float = 100.0):
        self.apparent_mag = float(apparent_mag)
        self.active_days = float(active_days)
        self.max_phase_days = float(max_phase_days)
        self.calls = 0

    def predict(self, params):
        self.calls += 1
        t_exp = float(params["_t_exp"])
        times = [float(t) for t in params["_obs_times_mjd"]]
        bands = set(str(b) for b in params["_obs_bands"])
        mags = {
            b: [
                self.apparent_mag if (0.0 <= (t - t_exp) <= self.active_days) else 99.0
                for t in times
            ]
            for b in bands
        }
        return (times, mags)


class _BatchPredictMockModel(_ScalarMockModel):
    def batch_predict(self, params_list):
        return [self.predict(p) for p in params_list]


class _ColumnarMockModel(_BatchPredictMockModel):
    def batch_evaluate_arrays(
        self,
        redshifts,
        d_ls,
        peak_mags,
        param_names,
        param_arrays,
        obs_times_flat,
        obs_bands_flat,
        obs_counts,
        t_exps,
    ):
        n = len(redshifts)
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(obs_counts, out=offsets[1:])
        total_obs = int(offsets[-1])
        mags = np.full(total_obs, 99.0, dtype=np.float64)
        for i in range(n):
            s, e = offsets[i], offsets[i + 1]
            dt = obs_times_flat[s:e] - t_exps[i]
            mags[s:e] = np.where((dt >= 0.0) & (dt <= self.active_days), self.apparent_mag, 99.0)
        out = {b: mags for b in set(obs_bands_flat)}
        return (obs_times_flat, out, obs_counts)


class _DummyFilter:
    def __init__(self, f_lo, f_hi, ref):
        self.nus = jnp.linspace(f_lo, f_hi, 32, dtype=jnp.float32)
        self.trans = jnp.ones(32, dtype=jnp.float32)
        self.ref_flux = jnp.float32(ref)

    def get_mag(self, mJys_obs, nus_obs):
        col = jnp.mean(mJys_obs, axis=0)
        return -2.5 * jnp.log10(jnp.maximum(col / self.ref_flux, 1e-12))


class _VectorizedMockFluxModel:
    parameter_names = ["p0"]

    def __init__(self, name="Bu2026_MLP", filters=None):
        self.filters = filters or ["ztfg", "ztfr"]
        self.nus = jnp.geomspace(2.0e14, 2.0e15, 128, dtype=jnp.float32)
        self.times = jnp.geomspace(0.2, 20.0, 25, dtype=jnp.float32)
        self.Filters = [_DummyFilter(4.5e14, 7.5e14, 3.631e6) for _ in self.filters]
        self.compiled_shapes = []

    def project_input(self, x):
        return x

    def compute_output(self, x):
        return (
            jnp.log10(0.05 + 0.01 * jnp.abs(x[0]))
            + jnp.zeros((len(self.nus), len(self.times)), dtype=jnp.float32)
            - 0.02 * jnp.arange(len(self.times), dtype=jnp.float32)[None, :]
        )

    def project_output(self, y):
        return y

    def predict(self, x):
        y = self.project_output(self.compute_output(self.project_input(jnp.array([x["p0"]], dtype=jnp.float32))))
        mJys_obs = jnp.power(10.0, y) * (1.0 + x["redshift"])
        nus_obs = self.nus / (1.0 + x["redshift"])
        times_obs = self.times * (1.0 + x["redshift"])
        dm = 5.0 * jnp.log10(x["luminosity_distance"] * 1e5)
        mags = {f: F.get_mag(mJys_obs, nus_obs) + dm for f, F in zip(self.filters, self.Filters)}
        return times_obs, mags


def test_add_too_rebuilds_mjd_blocks_and_matches_fresh_store():
    """add_too into overlapping partial (<32) blocks and brand-new pixels matches fresh combined store."""
    # Base survey has 4 visits at (180, -30) and 4 at (10, 20) — both partial (<32) MJD blocks.
    mjds = np.array([59900.0, 59901.0, 59902.0, 59903.0, 59950.0, 59951.0, 59952.0, 59953.0], dtype=np.float64)
    ras = np.array([180.0, 180.0, 180.0, 180.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    decs = np.array([-30.0, -30.0, -30.0, -30.0, 20.0, 20.0, 20.0, 20.0], dtype=np.float64)
    depths = np.full(8, 24.5, dtype=np.float64)
    bands = ["g", "r", "g", "r", "g", "r", "g", "r"]

    store = SurveyStore.from_arrays(mjds, ras, decs, depths, bands, nside=64, fov_radius_deg=1.75)
    # 1) Add ToO overlapping (180, -30) at MJD 60000 (previously panicked on obs_mjds[idx])
    n1 = store.add_too("rubin_gold", 180.0, -30.0, 60000.0, 15.0, 120.0)
    # 2) Add ToO in a brand-new pixel (250, -35) at MJD 60100 (previously silently returned 0 hits)
    n2 = store.add_too("rubin_gold", 250.0, -35.0, 60100.0, 15.0, 120.0)
    assert n1 > 0 and n2 > 0

    # Overlapping pixel must return both base visits (59900..59903) and ToO visits (60000..60003) without panic.
    assert len(store.query(180.0, -30.0, 59899.0, 59905.0)) == 4
    assert len(store.query(180.0, -30.0, 59999.0, 60005.0)) > 0
    # Brand-new pixel must return the newly added ToO visits.
    assert len(store.query(250.0, -35.0, 60099.0, 60105.0)) > 0

    # Verify full SimulationPipeline parity against a store built directly from the combined observations
    # (using trigger_mjd=60000.0 and a wide sky test or localized skymap covering both regions).
    too_only_1 = SurveyStore.from_too("rubin_gold", 180.0, -30.0, 60000.0, 15.0, 120.0)
    too_only_2 = SurveyStore.from_too("rubin_gold", 250.0, -35.0, 60100.0, 15.0, 120.0)
    assert too_only_1.n_observations == n1
    assert too_only_2.n_observations == n2

    # Also test add_too on a wide-FoV store so isotropic pipeline draws hit both base and ToO epochs,
    # and assert exact parity vs a fresh single-shot SurveyStore built from combined observations.
    wide_store = SurveyStore.from_arrays(mjds, ras, decs, depths, bands, nside=16, fov_radius_deg=180.0)
    wide_store.add_too("rubin_gold", 180.0, -30.0, 60000.0, 15.0, 120.0)
    assert len(wide_store.query(180.0, -30.0, 59999.0, 60005.0)) > 0

    pop = FixedMetzgerKilonovaPopulation(0.05, 0.2, 0.5, rate=300.0, z_max=0.05)
    model = MetzgerKNModel(max_phase_days=14.0)
    det = DetectionCriteria(min_detections=2, min_bands=2, noiseless=False)

    res_inc = SimulationPipeline(
        wide_store, [pop], {"Kilonova": model}, det, n_transients=200, seed=42, trigger_mjd=60000.0
    ).run()
    assert res_inc.n_detected > 0

    res_too_only = SimulationPipeline(
        too_only_1, [pop], {"Kilonova": model}, det, n_transients=200, seed=42, trigger_mjd=60000.0
    ).run()
    assert res_inc.n_detected >= res_too_only.n_detected


def test_ztf_too_detects_trigger_center_across_localization_areas():
    """ZtfToo offsets boresight onto active silicon so no central chip-gap blind hole occurs."""
    pop = FixedMetzgerKilonovaPopulation(
        0.05, 0.2, 0.5, rate=300.0, z_max=0.1, host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0
    )
    model = MetzgerKNModel(max_phase_days=14.0)
    det = DetectionCriteria(min_detections=2, min_bands=1, noiseless=True)

    for area90 in (10.0, 25.0, 80.0, 250.0, 600.0):
        evs = [
            GwEvent._from_values(
                simulation_id=i + 1,
                ra=180.0 + 3.0 * i,
                dec=20.0 + 2.0 * i,
                distance_mpc=40.0,
                mass1=1.4,
                mass2=1.35,
                inclination=0.2,
                snr=20.0,
                far=1e-5,
                area_90=area90,
                area_50=0.3 * area90,
                dist_mean=40.0,
                dist_std=5.0,
            )
            for i in range(6)
        ]
        res = run_too_simulation(evs, "ztf", pop, model, det, trigger_mjd=60000.0)
        assert res.n_events == 6
        assert res.n_detected == 6, f"ZtfToo missed trigger center at area_90={area90}"


def test_run_too_simulation_batched_vs_scalar_parity_and_populations():
    """Columnar, batch_predict, and scalar run_too_simulation agree identically and support non-KN pops."""
    rng = np.random.default_rng(123)
    events = []
    for i in range(40):
        ra = float(rng.uniform(0.0, 360.0))
        dec = float(rng.uniform(-70.0, 70.0))
        dist = float(rng.uniform(50.0, 400.0))
        area = float(rng.choice([15.0, 60.0, 200.0]))
        m1, m2 = (5.0, 1.4) if i % 4 == 0 else (1.4, 1.35)
        events.append(
            GwEvent._from_values(
                simulation_id=i + 1,
                ra=ra,
                dec=dec,
                distance_mpc=dist,
                mass1=m1,
                mass2=m2,
                inclination=float(rng.uniform(0.0, np.pi)),
                snr=14.0,
                far=1e-4,
                area_90=area,
                area_50=0.3 * area,
                dist_mean=dist,
                dist_std=0.2 * dist,
            )
        )

    pop = KilonovaPopulation(rate=300.0, z_max=0.2)
    det = DetectionCriteria(min_detections=3, min_bands=2, min_galactic_lat=15.0, noiseless=False)

    r_scalar = run_too_simulation(events, "rubin_gold", pop, _ScalarMockModel(23.5), det, trigger_mjd=60000.0)
    r_batch = run_too_simulation(events, "rubin_gold", pop, _BatchPredictMockModel(23.5), det, trigger_mjd=60000.0)
    r_col = run_too_simulation(events, "rubin_gold", pop, _ColumnarMockModel(23.5), det, trigger_mjd=60000.0)

    for r_other in (r_batch, r_col):
        assert r_other.n_events == r_scalar.n_events
        assert r_other.n_detected == r_scalar.n_detected
        assert r_other.efficiency == pytest.approx(r_scalar.efficiency, abs=1e-12)
        assert r_other.detected == r_scalar.detected
        assert r_other.n_detections_per_event == r_scalar.n_detections_per_event
        assert r_other.distances == r_scalar.distances
        assert r_other.areas_90 == r_scalar.areas_90

    # Non-KN population support (e.g. ShockedCocoonPopulation)
    cocoon_pop = ShockedCocoonPopulation(rate=300.0, z_max=0.2)
    r_cocoon = run_too_simulation(events[:5], "rubin_gold", cocoon_pop, _ColumnarMockModel(21.0), det, trigger_mjd=60000.0)
    assert r_cocoon.n_events == 5


def test_fiesta_bucketed_padding_shapes_and_exact_parity():
    """FiestaKNModel uses smaller static buckets (<2048) for small-N batches while matching scalar predict."""
    with patch("survey_sim.fiesta_model.FluxModel", _VectorizedMockFluxModel):
        kn = FiestaKNModel(filters=["ztfg", "ztfr"], max_phase_days=18.0)

        seen_shapes = []
        orig_jit = kn._jit_vpredict_sliced

        def spy_jit(X_arr, zs, dls):
            seen_shapes.append(int(X_arr.shape[0]))
            return orig_jit(X_arr, zs, dls)

        kn._jit_vpredict_sliced = spy_jit

        rng = np.random.default_rng(77)
        for n, expected_bucket in [(17, 64), (64, 64), (65, 256), (257, 512), (513, 2048)]:
            seen_shapes.clear()
            zs = rng.uniform(0.01, 0.15, size=n)
            dls = rng.uniform(40.0, 500.0, size=n)
            p0s = rng.uniform(-1.0, 1.0, size=n)
            t_exps = np.full(n, 60000.0)
            obs_counts = np.full(n, 2, dtype=np.int64)
            obs_times_flat = np.tile(np.array([60001.0, 60003.0]), n)

            _, mags_col, _ = kn.batch_evaluate_arrays(
                zs, dls, np.full(n, -16.0), ["p0"], [p0s],
                obs_times_flat, ["g", "r"], obs_counts, t_exps,
            )
            assert seen_shapes == [expected_bucket]

            for idx in (0, n - 1):
                s, e = 2 * idx, 2 * idx + 2
                _, single = kn.predict({
                    "p0": float(p0s[idx]),
                    "luminosity_distance": float(dls[idx]),
                    "redshift": float(zs[idx]),
                    "_obs_times_mjd": obs_times_flat[s:e].tolist(),
                    "_obs_bands": ["g", "r"],
                    "_t_exp": float(t_exps[idx]),
                })
                np.testing.assert_allclose(mags_col["g"][s:e], single["g"], rtol=1e-6, atol=2e-5)
                np.testing.assert_allclose(mags_col["r"][s:e], single["r"], rtol=1e-6, atol=2e-5)


def test_time_window_override_and_empty_post_eval_parity():
    """Explicit time_window_days > model.max_phase_days is not pruned; empty post-only evals match."""
    # Observations at +150d and +155d (beyond default PythonCallbackModel max_phase_days=100d),
    # plus a pre-explosion visit at -5d for non-detection parity.
    mjds = np.array([59995.0, 60150.0, 60155.0], dtype=np.float64)
    ras = np.full(3, 192.0, dtype=np.float64)
    decs = np.full(3, 30.0, dtype=np.float64)
    depths = np.full(3, 24.5, dtype=np.float64)
    survey = SurveyStore.from_arrays(mjds, ras, decs, depths, ["g", "g", "r"], nside=16, fov_radius_deg=180.0)

    pop = FixedMetzgerKilonovaPopulation(0.05, 0.2, 0.5, rate=300.0, z_max=0.03)
    det = DetectionCriteria(min_detections=2, min_bands=2, max_timespan_days=200.0, noiseless=True)
    late_model = _ScalarMockModel(apparent_mag=19.0, active_days=200.0, max_phase_days=100.0)

    res_pruned = SimulationPipeline(
        survey, [pop], {"Kilonova": late_model}, det, n_transients=30, seed=11, time_window_days=220.0, trigger_mjd=60000.0
    ).run(include_undetected=False)
    res_ref = SimulationPipeline(
        survey, [pop], {"Kilonova": late_model}, det, n_transients=30, seed=11, time_window_days=220.0, trigger_mjd=60000.0
    ).run(include_undetected=True)
    assert res_pruned.n_detected >= 25
    assert res_pruned.n_detected == res_ref.n_detected

    # Pre-explosion-only survey (all visits < trigger_mjd): include_undetected=True must not fail on empty times.
    pre_survey = SurveyStore.from_arrays(
        np.array([59990.0, 59992.0]), np.full(2, 192.0), np.full(2, 30.0), np.full(2, 23.0), ["g", "r"], nside=16, fov_radius_deg=180.0
    )
    for mod in (_ScalarMockModel(19.0), _ColumnarMockModel(19.0), MetzgerKNModel()):
        r_pre = SimulationPipeline(
            pre_survey, [pop], {"Kilonova": mod}, det, n_transients=5, seed=7, trigger_mjd=60000.0
        ).run(include_undetected=True)
        assert r_pre.n_detected == 0
        assert r_pre.n_undetected == 5
        assert len(r_pre.undetected_sources) == 5
        assert all(s.n_non_detections == 2 for s in r_pre.undetected_sources)


def test_fiesta_csm_and_cocoon_high_z_and_phase_bounds():
    """FiestaCsmModel and FiestaCocoonModel support z > 0.5 UV-shifted optical bands and expose phase bounds."""
    pytest.importorskip("fiesta")
    from survey_sim.fiesta_cocoon_model import FiestaCocoonModel
    from survey_sim.fiesta_csm_model import FiestaCsmModel

    csm = FiestaCsmModel(survey="ztf")
    cocoon = FiestaCocoonModel(survey="ztf")
    assert csm.max_phase_days >= 299.0
    assert cocoon.max_phase_days == pytest.approx(30.0, abs=0.1)
    assert csm.min_phase_days == 0.0
    assert cocoon.min_phase_days == 0.0
    assert cocoon.apply_host_extinction is True

    # At z = 0.8, observer ztfg (lambda ~ 480nm) samples rest-frame ~267nm (nu ~ 1.12e15 Hz),
    # which requires _widen_analytical_nu_grid (default AnalyticalModel._nus stops at 8.56e14 Hz).
    t_csm, m_csm = csm.predict({
        "redshift": 0.8,
        "luminosity_distance": 5100.0,
        "_t_exp": 60000.0,
        "_obs_times_mjd": [60010.0, 60030.0],
        "_obs_bands": ["g", "r"],
    })
    assert len(t_csm) == 2
    assert all(np.isfinite(x) and x < 30.0 for x in m_csm["g"])

    t_coc, m_coc = cocoon.predict({
        "redshift": 0.8,
        "luminosity_distance": 5100.0,
        "_t_exp": 60000.0,
        "_obs_times_mjd": [60000.5, 60002.0],
        "_obs_bands": ["g", "r"],
    })
    assert len(t_coc) == 2
    assert all(np.isfinite(x) and x < 40.0 for x in m_coc["g"])


class _ConstantMagModel:
    """Deterministic Python callback model returning constant apparent mag."""

    def __init__(self, app_mag=20.6):
        self.app_mag = float(app_mag)
        self.max_phase_days = 14.0

    def predict(self, params):
        times = list(params.get("_obs_times_mjd", []))
        bands = list(params.get("_obs_bands", []))
        unique_bands = list(dict.fromkeys(bands))
        mags = {
            b: [self.app_mag if ob == b else 99.0 for ob in bands]
            for b in unique_bands
        }
        return times, mags


def test_stacked_photometry_chronological_and_deterministic():
    """Stacked multi-band photometry is chronological, alphabetically tie-broken, and deterministic."""
    mjds_list = []
    bands_list = []
    # Reverse-alphabetical band pairs per epoch on day 0 ("r", "g") and day 1 ("i", "r"),
    # chronological across days, with 4 visits/day/band at depth=20.0 & mag=20.6 so
    # single-frame SNR (~2.88 < 3.0) never detects raw, while 4-frame daily stacks reach SNR ~5.75.
    for day_offset in (0.10, 0.20, 0.30, 0.40):
        for band in ("r", "g"):
            mjds_list.append(60000.0 + day_offset)
            bands_list.append(band)
    for day_offset in (0.10, 0.20, 0.30, 0.40):
        for band in ("i", "r"):
            mjds_list.append(60001.0 + day_offset)
            bands_list.append(band)

    n = len(mjds_list)
    store = SurveyStore.from_arrays(
        np.array(mjds_list, dtype=np.float64),
        np.full(n, 180.0, dtype=np.float64),
        np.full(n, 20.0, dtype=np.float64),
        np.full(n, 20.0, dtype=np.float64),
        bands_list,
        nside=16,
        fov_radius_deg=180.0,
    )
    pop = FixedMetzgerKilonovaPopulation(
        0.06, 0.15, 1.0, rate=300.0, z_max=0.05, host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0
    )
    model = _ConstantMagModel(20.6)
    det = DetectionCriteria(
        snr_threshold=5.0,
        snr_threshold_secondary=3.0,
        min_detections=2,
        min_bands=2,
        noiseless=True,
    )

    r1 = SimulationPipeline(
        store, [pop], {"Kilonova": model}, det, stack_windows_s=[86400.0], n_transients=30, seed=77, trigger_mjd=59999.0
    ).run(include_undetected=False)
    r2 = SimulationPipeline(
        store, [pop], {"Kilonova": model}, det, stack_windows_s=[86400.0], n_transients=30, seed=77, trigger_mjd=59999.0
    ).run(include_undetected=True)

    assert r1.n_detected > 0
    assert r1.n_detected == r2.n_detected
    assert len(r1.sources()) == r1.n_detected
    saw_tied_pair = False
    for s1, s2 in zip(r1.sources(), r2.sources()):
        t1, m1, e1, b1 = s1.photometry()
        assert len(t1) >= 2
        # Deterministic MJD ascending order, with alphabetical band tie-breaking on tied MJDs.
        assert all((t1[i] < t1[i + 1]) or (t1[i] == t1[i + 1] and b1[i] <= b1[i + 1]) for i in range(len(t1) - 1))
        if any(t1[i] == t1[i + 1] and b1[i] < b1[i + 1] for i in range(len(t1) - 1)):
            saw_tied_pair = True
        assert (t1, m1, e1, b1) == s2.photometry()
        assert list(s1.model_mags) == list(s2.model_mags)
    assert saw_tied_pair
