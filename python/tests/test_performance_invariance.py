"""Regression tests verifying that performance optimizations preserve bit-for-bit results."""
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from survey_sim import (
    DetectionCriteria,
    FixedMetzgerKilonovaPopulation,
    KilonovaPopulation,
    MetzgerKNModel,
    SimulationPipeline,
    SurveyStore,
)
from survey_sim.fiesta_model import FiestaKNModel


class _CountingLinearModel:
    """Linearly fading mock callback model that counts evaluated transients and total obs."""

    apply_host_extinction = False

    def __init__(self, apparent_mag: float = 19.0, fade_rate: float = 0.6, max_phase_days: float = 14.0):
        self.apparent_mag = float(apparent_mag)
        self.fade_rate = float(fade_rate)
        self.max_phase_days = float(max_phase_days)
        self.min_phase_days = 0.2
        self.eval_count = 0
        self.obs_count = 0

    def batch_predict(self, params_list):
        raise NotImplementedError("Expected columnar batch_evaluate_arrays path")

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
        self.eval_count += n
        self.obs_count += len(obs_times_flat)
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(obs_counts, out=offsets[1:])
        total_obs = int(offsets[-1])
        mags = np.full(total_obs, 99.0, dtype=np.float64)
        for i in range(n):
            s, e = offsets[i], offsets[i + 1]
            dt = obs_times_flat[s:e] - t_exps[i]
            active = (dt >= self.min_phase_days * (1.0 + redshifts[i])) & (
                dt <= self.max_phase_days * (1.0 + redshifts[i])
            )
            mags[s:e] = np.where(active, self.apparent_mag + self.fade_rate * dt, 99.0)
        out = {b: mags for b in ("g", "r")}
        for b in set(obs_bands_flat):
            if b not in out:
                out[b] = [99.0] * total_obs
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
    """Full-attribute mock FluxModel exercising FiestaKNModel's optical-sliced JAX path."""

    parameter_names = ["p0"]

    def __init__(self, name="Bu2026_MLP", filters=None):
        self.filters = filters or ["ztfg", "ztfr"]
        self.nus = jnp.geomspace(2.0e14, 2.0e15, 128, dtype=jnp.float32)
        self.times = jnp.geomspace(0.2, 20.0, 25, dtype=jnp.float32)
        self.Filters = [_DummyFilter(4.5e14, 7.5e14, 3.631e6) for _ in self.filters]

    def project_input(self, x):
        return x

    def compute_output(self, x):
        # Spectral density slightly brighter for p0 > 0, mild cooling decay with time
        return jnp.log10(0.05 + 0.01 * jnp.abs(x[0])) + jnp.zeros(
            (len(self.nus), len(self.times)), dtype=jnp.float32
        ) - 0.02 * jnp.arange(len(self.times), dtype=jnp.float32)[None, :]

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

    def vpredict(self, X):
        times_list, mags_acc = [], {f: [] for f in self.filters}
        for i in range(len(X["p0"])):
            t_i, m_i = self.predict({k: X[k][i] for k in X})
            times_list.append(t_i)
            for f in self.filters:
                mags_acc[f].append(m_i[f])
        return jnp.stack(times_list), {f: jnp.stack(v) for f, v in mags_acc.items()}


def test_unsorted_mjd_block_query_matches_chronological_pipeline():
    """Shuffling survey observation order must yield bit-identical detections and <VT>."""
    rng = np.random.default_rng(7)
    n_vis = 60
    # Spread across 2000 days so multiple 32-element MJD blocks form cleanly when shuffled
    ras = rng.choice([180.0, 181.2, 12.0], size=n_vis)
    decs = rng.choice([25.0, 26.0, -20.0], size=n_vis)
    mjds = np.sort(rng.uniform(59000.0, 61000.0, size=n_vis))
    depths = np.full(n_vis, 20.8, dtype=np.float64)
    bands = [b for b in np.tile(["g", "r", "i"], n_vis // 3 + 1)[:n_vis]]

    perm = rng.permutation(n_vis)
    s_sorted = SurveyStore.from_arrays(mjds, ras, decs, depths, bands, 64, 5.0)
    s_shuf = SurveyStore.from_arrays(
        mjds[perm], ras[perm], decs[perm], depths[perm], [bands[i] for i in perm], 64, 5.0
    )

    pop = FixedMetzgerKilonovaPopulation(0.06, 0.15, 1.0, rate=300.0, z_max=0.08)
    model = MetzgerKNModel(max_phase_days=14.0)
    det = DetectionCriteria(
        snr_threshold=5.0,
        snr_threshold_secondary=5.0,
        min_detections=2,
        min_detections_primary=2,
        max_timespan_days=14.0,
        min_time_separation_hours=3.0,
        require_fast_transient=True,
        min_rise_rate=99.0,
        min_fade_rate=0.3,
        min_galactic_lat=15.0,
        min_bands=2,
        noiseless=False,
    )

    r1 = SimulationPipeline(s_sorted, [pop], {"Kilonova": model}, det, n_transients=2000, seed=55).run()
    r2 = SimulationPipeline(s_shuf, [pop], {"Kilonova": model}, det, n_transients=2000, seed=55).run()

    assert r1.n_detected == r2.n_detected
    assert abs(r1.rate_summaries[0].effective_vt_gpc3_yr - r2.rate_summaries[0].effective_vt_gpc3_yr) == 0.0
    for s1, s2 in zip(r1.sources(), r2.sources()):
        assert np.isclose(s1.z, s2.z, atol=0.0)
        assert sorted(s1.photometry()[1]) == sorted(s2.photometry()[1])


def test_pre_eval_pruning_exact_equivalence_and_reduction():
    """Pre-eval |b|, multi-band, span, dedup, and post-explosion slicing preserve exact outputs."""
    ras = np.array([192.0] * 16 + [100.0] * 16, dtype=np.float64)
    decs = np.array([30.0] * 16 + [5.0] * 16, dtype=np.float64)  # 2nd field is |b| < 15 deg
    mjds = np.tile(np.linspace(60000.0, 60010.0, 16), 2)
    depths = np.full(32, 21.0, dtype=np.float64)
    bands = ["g" if i % 2 == 0 else "r" for i in range(32)]
    survey = SurveyStore.from_arrays(mjds, ras, decs, depths, bands, 16, 40.0)

    pop = KilonovaPopulation(rate=500.0, z_max=0.05)
    for stack_windows in (None, [86400.0]):
        det = DetectionCriteria(
            snr_threshold=5.0,
            snr_threshold_secondary=3.0,
            min_detections=2,
            min_detections_primary=1,
            max_timespan_days=14.0,
            rolling_window_days=10.0 if stack_windows is None else None,
            min_time_separation_hours=3.0 if stack_windows is None else 0.0,
            require_fast_transient=(stack_windows is None),
            min_rise_rate=99.0,
            min_fade_rate=0.3,
            early_detection_fast_days=0.25 if stack_windows is None else 0.0,
            min_galactic_lat=15.0,
            min_bands=2,
            min_per_band=1,
            rate_dedup_window_days=0.02,
            noiseless=False,
        )
        m_pruned = _CountingLinearModel()
        m_ref = _CountingLinearModel()

        res_pruned = SimulationPipeline(
            survey, [pop], {"Kilonova": m_pruned}, det, stack_windows_s=stack_windows, n_transients=600, seed=99
        ).run(include_undetected=False)
        res_ref = SimulationPipeline(
            survey, [pop], {"Kilonova": m_ref}, det, stack_windows_s=stack_windows, n_transients=600, seed=99
        ).run(include_undetected=True)

        assert res_pruned.n_detected == res_ref.n_detected
        assert m_pruned.eval_count < m_ref.eval_count
        if stack_windows is None:
            assert m_pruned.obs_count < m_ref.obs_count
        assert np.isclose(
            res_pruned.rate_summaries[0].effective_vt_gpc3_yr,
            res_ref.rate_summaries[0].effective_vt_gpc3_yr,
            atol=1e-15,
        )
        assert len(res_pruned.sources()) == len(res_ref.sources())
        for sp, sr in zip(res_pruned.sources(), res_ref.sources()):
            assert sp.photometry() == sr.photometry()
            assert sp.non_detections() == sr.non_detections()


def test_fiesta_sliced_padded_chunk_matches_predict_and_handles_zero_obs():
    """Sliced JAX vpredict + tail-chunk padding + zero-obs fast path match scalar predict."""
    with patch("survey_sim.fiesta_model.FluxModel", _VectorizedMockFluxModel):
        kn = FiestaKNModel(filters=["ztfg", "ztfr"], max_phase_days=18.0)

        # N=2051 spans a full 2048 chunk plus a 3-element padded tail chunk, plus 0-obs edge cases.
        n = 2051
        rng = np.random.default_rng(1234)
        zs = rng.uniform(0.01, 0.15, size=n)
        dls = rng.uniform(40.0, 600.0, size=n)
        p0s = rng.uniform(-1.0, 1.0, size=n)
        t_exps = np.full(n, 60000.0)
        obs_counts = np.full(n, 3, dtype=np.int64)
        obs_counts[0] = 0
        obs_counts[-1] = 0

        obs_times_list = []
        for i in range(n):
            if obs_counts[i] > 0:
                obs_times_list.append(t_exps[i] + np.array([0.5, 2.0, 6.0]))
        obs_times_flat = np.concatenate(obs_times_list)

        _, mags_col, counts_out = kn.batch_evaluate_arrays(
            zs,
            dls,
            np.full(n, -16.0),
            ["p0"],
            [p0s],
            obs_times_flat,
            ["g", "r", "i"],
            obs_counts,
            t_exps,
        )
        assert list(counts_out) == list(obs_counts)
        assert len(mags_col["i"]) == len(obs_times_flat)
        assert all(m == 99.0 for m in mags_col["i"])

        # Compare spot samples from first chunk and padded tail chunk against scalar predict()
        offs = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(obs_counts, out=offs[1:])
        for idx in (1, 1024, 2047, 2048, 2049):
            s, e = offs[idx], offs[idx + 1]
            _, single = kn.predict(
                {
                    "p0": float(p0s[idx]),
                    "luminosity_distance": float(dls[idx]),
                    "redshift": float(zs[idx]),
                    "_obs_times_mjd": obs_times_flat[s:e].tolist(),
                    "_obs_bands": ["g", "r", "r"],
                    "_t_exp": float(t_exps[idx]),
                }
            )
            np.testing.assert_allclose(mags_col["g"][s:e], single["g"], rtol=1e-6, atol=2e-5)
            np.testing.assert_allclose(mags_col["r"][s:e], single["r"], rtol=1e-6, atol=2e-5)

        # Zero-obs edge case must return empty arrays cleanly without searchsorted error
        ot0, m0, oc0 = kn.batch_evaluate_arrays(
            zs[:2], dls[:2], np.full(2, -16.0), ["p0"], [p0s[:2]],
            np.empty(0), ["g", "i"], np.zeros(2, dtype=np.int64), t_exps[:2],
        )
        assert len(ot0) == 0 and len(m0["g"]) == 0 and m0["i"] == [] and list(oc0) == [0, 0]


class _Fixed7DMockFluxModel(_VectorizedMockFluxModel):
    parameter_names = [
        "log10_mej_dyn", "v_ej_dyn", "Ye_dyn",
        "log10_mej_wind", "v_ej_wind", "Ye_wind", "inclination_EM",
    ]


def _assert_sources_hex_equal(a, b):
    assert len(a) == len(b)
    for sa, sb in zip(a, b):
        assert sa.z.hex() == sb.z.hex()
        assert sa.ra.hex() == sb.ra.hex() and sa.dec.hex() == sb.dec.hex()
        assert [float(m).hex() for m in sa.model_mags] == [float(m).hex() for m in sb.model_mags]
        assert sa.photometry()[1] == sb.photometry()[1]


def test_fixed_bu2026_spectrum_reuse_and_filter2_zero_ulp():
    """Fixed-7D spectrum reuse + min_abs_mag_table Filter 2 match unpruned XLA at 0-ULP."""
    from survey_sim import FixedBu2026KilonovaPopulation

    rng = np.random.default_rng(314)
    n_vis = 90
    survey = SurveyStore.from_arrays(
        np.sort(rng.uniform(60000.0, 60030.0, size=n_vis)),
        rng.choice([192.0, 210.0], size=n_vis),
        rng.choice([28.0, 35.0], size=n_vis),
        np.full(n_vis, 21.5),
        ["g" if i % 2 == 0 else "r" for i in range(n_vis)],
        16,
        35.0,
    )
    pop = FixedBu2026KilonovaPopulation(-1.7, 0.2, 0.15, -1.1, 0.1, 0.35, 0.45, rate=500.0, z_max=0.15)
    det = DetectionCriteria(
        snr_threshold=5.0, snr_threshold_secondary=3.0, min_detections=2,
        min_detections_primary=1, max_timespan_days=14.0, min_galactic_lat=15.0,
    )

    with patch("survey_sim.fiesta_model.FluxModel", _Fixed7DMockFluxModel):
        kn_opt = FiestaKNModel(filters=["ztfg", "ztfr"])
        kn_ref = FiestaKNModel(filters=["ztfg", "ztfr"])
        orig_jit = kn_ref._jit_vpredict_sliced
        # Wrapping _jit_vpredict_sliced disables fixed-7D dedup and min_abs_mag_table Filter 2
        # while executing the exact same XLA GEMM kernels on buckets >= 256.
        kn_ref._jit_vpredict_sliced = lambda X, z, d: orig_jit(X, z, d)

        r_opt = SimulationPipeline(survey, [pop], {"Kilonova": kn_opt}, det, n_transients=400, seed=42).run()
        r_ref = SimulationPipeline(survey, [pop], {"Kilonova": kn_ref}, det, n_transients=400, seed=42).run()

    assert r_opt.n_detected == r_ref.n_detected
    assert r_opt.rate_summaries[0].effective_vt_gpc3_yr.hex() == r_ref.rate_summaries[0].effective_vt_gpc3_yr.hex()
    _assert_sources_hex_equal(r_opt.sources(), r_ref.sources())


def test_metzger_wien_filter2_zero_ulp_low_and_fiducial_snr():
    """MetzgerKN Wien-peak Filter 2 matches unpruned include_undetected=True at 0-ULP."""
    n_vis = 60
    rng = np.random.default_rng(2718)
    survey = SurveyStore.from_arrays(
        np.sort(rng.uniform(60000.0, 60025.0, size=n_vis)),
        np.full(n_vis, 195.0),
        np.full(n_vis, 30.0),
        np.full(n_vis, 20.6),
        ["g" if i % 2 == 0 else "r" for i in range(n_vis)],
        16,
        30.0,
    )
    pop = FixedMetzgerKilonovaPopulation(0.005, 0.25, 10.0, rate=1000.0, z_max=0.15)
    model = MetzgerKNModel(max_phase_days=15.0)
    for snr, min_det in ((3.0, 1), (5.0, 2)):
        det = DetectionCriteria(
            snr_threshold=snr, snr_threshold_secondary=snr - 1.0,
            min_detections=min_det, min_detections_primary=1, max_timespan_days=14.0,
        )
        r_opt = SimulationPipeline(survey, [pop], {"Kilonova": model}, det, n_transients=600, seed=11).run(include_undetected=False)
        r_ref = SimulationPipeline(survey, [pop], {"Kilonova": model}, det, n_transients=600, seed=11).run(include_undetected=True)
        assert r_opt.n_detected == r_ref.n_detected
        assert r_opt.rate_summaries[0].effective_vt_gpc3_yr.hex() == r_ref.rate_summaries[0].effective_vt_gpc3_yr.hex()
        _assert_sources_hex_equal(r_opt.sources(), r_ref.sources())


def test_outer_chunking_and_run_multi_zero_ulp():
    """Outer chunking (>73,728) + run_multi (dict and list, mixed regimes) match run() at 0-ULP."""
    rng = np.random.default_rng(999)
    n_vis = 40
    survey = SurveyStore.from_arrays(
        np.sort(rng.uniform(60000.0, 60060.0, size=n_vis)),
        rng.choice([192.0, 240.0], size=n_vis),
        rng.choice([25.0, -35.0], size=n_vis),
        np.full(n_vis, 20.8),
        ["g" if i % 2 == 0 else "r" for i in range(n_vis)],
        8,
        25.0,
    )
    p1 = FixedMetzgerKilonovaPopulation(0.015, 0.25, 1.0, rate=1000.0, z_max=0.12)
    p2 = KilonovaPopulation(rate=500.0, z_max=0.12)
    m_kn = MetzgerKNModel(max_phase_days=14.0)
    regimes = {
        "loose": DetectionCriteria(snr_threshold=3.0, snr_threshold_secondary=2.0, min_detections=1, min_detections_primary=1, max_timespan_days=20.0),
        "strict": DetectionCriteria(snr_threshold=5.0, snr_threshold_secondary=3.0, min_detections=2, min_detections_primary=1, max_timespan_days=10.0, min_galactic_lat=15.0),
    }

    # 1. Outer-chunked (>73,728) multi-population run_multi vs separate run() calls
    multi_dict = SimulationPipeline(
        survey, [("PopA", p1), ("PopB", p2)], {"PopA": m_kn, "PopB": m_kn}, regimes["strict"], n_transients=80_000, seed=77
    ).run_multi(regimes)
    multi_list = SimulationPipeline(
        survey, [("PopA", p1), ("PopB", p2)], {"PopA": m_kn, "PopB": m_kn}, regimes["strict"], n_transients=80_000, seed=77
    ).run_multi([regimes["loose"], regimes["strict"]])
    for idx_k, name_k in enumerate(("loose", "strict")):
        ref = SimulationPipeline(
            survey, [("PopA", p1), ("PopB", p2)], {"PopA": m_kn, "PopB": m_kn}, regimes[name_k], n_transients=80_000, seed=77
        ).run()
        for got in (multi_dict[name_k], multi_list[idx_k]):
            assert got.n_detected == ref.n_detected
            assert [s.effective_vt_gpc3_yr.hex() for s in got.rate_summaries] == [s.effective_vt_gpc3_yr.hex() for s in ref.rate_summaries]
            _assert_sources_hex_equal(got.sources(), ref.sources())

    # 2. Small-N <=64 vs >=256 XLA bucket guard on run_multi with FiestaKNModel
    from survey_sim import FixedBu2026KilonovaPopulation

    with patch("survey_sim.fiesta_model.FluxModel", _Fixed7DMockFluxModel):
        kn = FiestaKNModel(filters=["ztfg", "ztfr"])
        bu = FixedBu2026KilonovaPopulation(-1.7, 0.2, 0.15, -1.1, 0.1, 0.35, 0.45, rate=1000.0, z_max=0.10)
        small_regs = {
            "gal0": DetectionCriteria(snr_threshold=4.0, snr_threshold_secondary=3.0, min_detections=1, min_detections_primary=1, max_timespan_days=14.0, min_galactic_lat=0.0),
            "gal20": DetectionCriteria(snr_threshold=4.0, snr_threshold_secondary=3.0, min_detections=1, min_detections_primary=1, max_timespan_days=14.0, min_galactic_lat=20.0),
        }
        m_small = SimulationPipeline(survey, [bu], {"Kilonova": kn}, small_regs["gal0"], n_transients=45, seed=19).run_multi(small_regs)
        for name_k, crit in small_regs.items():
            ref = SimulationPipeline(survey, [bu], {"Kilonova": kn}, crit, n_transients=45, seed=19).run()
            assert m_small[name_k].n_detected == ref.n_detected
            _assert_sources_hex_equal(m_small[name_k].sources(), ref.sources())
