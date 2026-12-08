import json
import math
import pathlib
import tempfile

import numpy as np
import pytest

import survey_sim
from survey_sim import (
    AfterglowPopulation,
    DetectionCriteria,
    KilonovaPopulation,
    MetzgerKNModel,
    ParametricModel,
    SimulationPipeline,
    SupernovaIbcPopulation,
    SurveyStore,
)
from survey_sim.serialization import _MockRateSummary, _MockSimulationResult, load_result, save_result


class _ConstantApparentMagModel:
    """Deterministic Python callback model returning a constant pre-extinction apparent magnitude."""

    def __init__(self, apparent_mag: float, apply_host_extinction: bool = False):
        self.apparent_mag = float(apparent_mag)
        self.apply_host_extinction = apply_host_extinction

    def batch_predict(self, params_list):
        out = []
        for p in params_list:
            times = list(p["_obs_times_mjd"])
            bands = {}
            for b in set(p["_obs_bands"]):
                bands[b] = [self.apparent_mag] * len(times)
            out.append((times, bands))
        return out


def _single_field_survey(n_visits: int = 8, depth: float = 20.5, fov_radius_deg: float = 30.0):
    mjds = np.linspace(60000.0, 60014.0, n_visits, dtype=np.float64)
    ras = np.full(n_visits, 192.85948, dtype=np.float64)   # NGP -> E(B-V) ~ 0.01
    decs = np.full(n_visits, 27.12825, dtype=np.float64)
    depths = np.full(n_visits, depth, dtype=np.float64)
    bands = ["r"] * n_visits
    return SurveyStore.from_arrays(mjds, ras, decs, depths, bands, 64, fov_radius_deg)


def test_sky_flux_noise_thresholding_and_detected_source_metadata():
    """Verify linear sky-flux Gaussian noise scatters threshold sources and records model_mags + metadata."""
    survey = _single_field_survey(n_visits=10, depth=20.5, fov_radius_deg=60.0)
    # Place source slightly fainter than 20.5 mag (plus MW extinction >= 0.02 mag at NGP)
    # so noiseless SNR < 5.0 everywhere in the field, while noisy sky-flux upward fluctuations
    # cross 5-sigma on a fraction of visits.
    model = _ConstantApparentMagModel(apparent_mag=20.50, apply_host_extinction=False)
    pop = KilonovaPopulation(
        rate=1000.0,
        z_max=0.05,
        peak_abs_mag=-16.0,
        host_av_mean=0.25,
        host_av_std=0.05,
        host_av_max=1.0,
    )

    det_noiseless = DetectionCriteria(
        snr_threshold=5.0,
        snr_threshold_secondary=5.0,
        min_detections=2,
        min_detections_primary=2,
        min_bands=1,
        noiseless=True,
    )
    det_noisy = DetectionCriteria(
        snr_threshold=5.0,
        snr_threshold_secondary=5.0,
        min_detections=2,
        min_detections_primary=2,
        min_bands=1,
        noiseless=False,
    )

    res_noiseless = SimulationPipeline(
        survey, [pop], {"Kilonova": model}, det_noiseless, n_transients=600, seed=123
    ).run()
    res_noisy = SimulationPipeline(
        survey, [pop], {"Kilonova": model}, det_noisy, n_transients=600, seed=123
    ).run()

    assert res_noiseless.n_detected == 0
    assert res_noisy.n_detected > 0

    src = res_noisy.get_source(0)
    times, obs_mags, errs, bands = src.photometry()
    assert len(src.model_mags) == len(obs_mags)
    assert 0.0 <= src.ra < 360.0
    assert -90.0 <= src.dec <= 90.0
    assert src.mw_extinction_av > 0.0
    assert src.host_extinction_av > 0.0
    # Because true post-extinction mag > 20.50 and threshold is 20.5, every detected point
    # had a positive sky-flux fluctuation (observed_mag < model_mag).
    for m_obs, m_mod in zip(obs_mags, src.model_mags):
        assert m_obs <= 20.5 + 1e-9
        assert m_mod > 20.50
        assert m_obs < m_mod

    # Check noiseless exact match when bright enough
    bright_model = _ConstantApparentMagModel(apparent_mag=18.5)
    res_bright_noiseless = SimulationPipeline(
        survey, [pop], {"Kilonova": bright_model}, det_noiseless, n_transients=200, seed=123
    ).run()
    assert res_bright_noiseless.n_detected > 0
    bsrc = res_bright_noiseless.get_source(0)
    _, b_obs_mags, _, _ = bsrc.photometry()
    np.testing.assert_allclose(b_obs_mags, bsrc.model_mags, rtol=0.0, atol=1e-12)

    # JSON serialization roundtrip preserves new DetectedSource fields
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "noisy.json"
        save_result(res_noisy, p, truncate=False)
        restored = load_result(p)
        rsrc = restored.get_source(0)
        assert math.isclose(rsrc.ra, src.ra, rel_tol=1e-12)
        assert math.isclose(rsrc.dec, src.dec, rel_tol=1e-12)
        assert math.isclose(rsrc.mw_extinction_av, src.mw_extinction_av, rel_tol=1e-12)
        assert math.isclose(rsrc.host_extinction_av, src.host_extinction_av, rel_tol=1e-12)
        np.testing.assert_allclose(rsrc.model_mags, src.model_mags, rtol=1e-12, atol=1e-12)


def test_truncate_payload_preserves_tiny_effective_vt_in_rate_summaries():
    """Regression test: save_result(..., truncate=True) must not round tiny effective_vt_gpc3_yr to 0."""
    rs = _MockRateSummary(
        {
            "transient_type": "Kilonova",
            "volumetric_rate": 300.0,
            "detections_per_year": 300.0 * 3.14159265e-7 / 2.0,
            "detections_total": 300.0 * 3.14159265e-7,
            "overall_efficiency": 1e-4,
            "n_simulated": 100000,
            "n_detected": 10,
            "z_max": 0.3,
            "survey_omega_sr": 6.0,
            "survey_duration_years": 2.0,
            "effective_vt_gpc3_yr": 3.14159265e-7,
        }
    )
    sim = _MockSimulationResult(100000, 10, [rs], [])
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td) / "tiny_vt.json"
        save_result(sim, out, truncate=True)
        with open(out, "r") as f:
            raw = json.load(f)
        assert math.isclose(
            raw["rate_summaries"][0]["effective_vt_gpc3_yr"],
            3.14159265e-7,
            rel_tol=1e-12,
        )


def test_zero_min_rise_rate_disables_rise_requirement_for_pure_fader():
    """Setting min_rise_rate=0.0 must disable the rise-rate check rather than rejecting pure faders."""
    mjds = np.array([60001.0, 60002.0, 60003.0], dtype=np.float64)
    ras = np.full(3, 192.85948, dtype=np.float64)
    decs = np.full(3, 27.12825, dtype=np.float64)
    depths = np.full(3, 22.0, dtype=np.float64)
    survey = SurveyStore.from_arrays(mjds, ras, decs, depths, ["r", "r", "r"], 64, 90.0)

    class _PureFaderModel:
        apply_host_extinction = False

        def batch_predict(self, params_list):
            out = []
            for p in params_list:
                times = list(p["_obs_times_mjd"])
                t0 = p["_t_exp"]
                # Monotonically fading at 0.8 mag/day after trigger
                mags = [18.0 + 0.8 * max(0.0, t - t0) for t in times]
                out.append((times, {"r": mags}))
            return out

    pop = KilonovaPopulation(rate=100.0, z_max=0.05, peak_abs_mag=-16.0, host_av_mean=0.0, host_av_std=0.0)
    det_fade_only = DetectionCriteria(
        snr_threshold=5.0,
        snr_threshold_secondary=5.0,
        min_detections=2,
        min_bands=1,
        require_fast_transient=True,
        min_rise_rate=0.0,
        min_fade_rate=0.3,
        noiseless=True,
    )
    res = SimulationPipeline(
        survey,
        [pop],
        {"Kilonova": _PureFaderModel()},
        det_fade_only,
        n_transients=100,
        seed=7,
        trigger_mjd=60000.5,
    ).run()
    assert res.n_detected > 0


def test_detectability_gate_zero_false_negatives_for_callback_model_with_faint_instance_mag():
    """PythonCallbackModel must not be pruned by a faint instance.peak_abs_mag < -5.0."""
    survey = _single_field_survey(n_visits=6, depth=20.5, fov_radius_deg=45.0)
    # instance.peak_abs_mag = -11.0 at z ~ 0.04 would give m ~ 25.3 > 20.5 if the gate trusted
    # instance.peak_abs_mag, whereas the callback model actually predicts 18.2 mag!
    pop = KilonovaPopulation(rate=100.0, z_max=0.05, peak_abs_mag=-11.0, host_av_mean=0.0, host_av_std=0.0)
    model = _ConstantApparentMagModel(apparent_mag=18.2)
    det = DetectionCriteria(min_detections=2, min_bands=1, noiseless=False)

    res_gated = SimulationPipeline(
        survey, [pop], {"Kilonova": model}, det, n_transients=300, seed=99
    ).run(include_undetected=False)
    res_ungated = SimulationPipeline(
        survey, [pop], {"Kilonova": model}, det, n_transients=300, seed=99
    ).run(include_undetected=True)

    assert res_gated.n_detected > 0
    assert res_gated.n_detected == res_ungated.n_detected


def test_unbinned_horvitz_thompson_vt_matches_exact_cosmological_integral():
    """Verify unbinned <VT> matches exact T * int_0^{z_max} (dV_c/dz)/(1+z) dz for 100% efficiency."""
    # Build an all-sky (fov_radius_deg=180), ultra-deep (35 mag) cadence spanning 1 year + tail
    # Wait: duration_years of SurveyStore is (mjd_max - mjd_min) / 365.25, and pop generates t_exp
    # uniformly in [mjd_min, mjd_max]. With daily all-sky visits and min_detections=1, every single
    # event except possibly one exploding after the final visit is detected; using trigger_mjd
    # pins t_exp inside the survey so efficiency == 1.0 identically!
    mjds = np.array([60000.0, 60182.625, 60365.25], dtype=np.float64)
    ras = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    decs = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    depths = np.array([89.5, 89.5, 89.5], dtype=np.float64)
    survey = SurveyStore.from_arrays(mjds, ras, decs, depths, ["r", "r", "r"], 16, 180.0)

    z_max = 0.30
    pop = KilonovaPopulation(rate=50.0, z_max=z_max, peak_abs_mag=-16.0, host_av_mean=0.0, host_av_std=0.0)
    # Use apparent_mag = -200.0 so even behind the Galactic Center midplane
    # post-extinction apparent mag stays strictly below the 90.0 non-detection sentinel,
    # guaranteeing 100.0% efficiency across all 4*pi sr and [0, z_max].
    model = _ConstantApparentMagModel(apparent_mag=-200.0, apply_host_extinction=False)
    det = DetectionCriteria(min_detections=1, min_bands=1, snr_threshold=5.0, noiseless=True)

    n_sim = 4000
    res = SimulationPipeline(
        survey,
        [pop],
        {"Kilonova": model},
        det,
        n_transients=n_sim,
        seed=2026,
        trigger_mjd=60182.0,
    ).run()

    assert res.n_detected == n_sim
    rs = res.rate_summaries[0]

    # Exact integral in flat Planck18 LambdaCDM (H0 = 67.4, Omega_m = 0.315, c = 299792.458 km/s)
    c_km_s = 299792.458
    h0 = 67.4
    om = 0.315
    ol = 1.0 - om
    d_h_gpc = (c_km_s / h0) * 1e-3

    z_grid = np.linspace(0.0, z_max, 4001)
    ez = np.sqrt(om * (1.0 + z_grid) ** 3 + ol)
    # Comoving radial distance D_C(z) via cumulative trapezoid
    inv_ez = 1.0 / ez
    dc_gpc = np.zeros_like(z_grid)
    dc_gpc[1:] = d_h_gpc * np.cumsum(0.5 * (inv_ez[:-1] + inv_ez[1:]) * np.diff(z_grid))
    dv_dz = 4.0 * math.pi * d_h_gpc * (dc_gpc ** 2) / ez
    vt_exact = float(np.trapezoid(dv_dz / (1.0 + z_grid), z_grid)) * rs.survey_duration_years

    # Monte Carlo standard error on V_tot * E[1/(1+z)] is < 0.08% at N=4000
    rel_err = abs(rs.effective_vt_gpc3_yr - vt_exact) / vt_exact
    assert rel_err < 0.006, f"VT={rs.effective_vt_gpc3_yr:.6f} vs exact={vt_exact:.6f} (rel_err={rel_err:.4%})"
    assert math.isclose(rs.detections_total, 50.0 * rs.effective_vt_gpc3_yr, rel_tol=1e-12)


def test_newly_exposed_snibc_and_afterglow_python_populations():
    """SupernovaIbcPopulation and AfterglowPopulation must construct and run cleanly from Python."""
    survey = _single_field_survey(n_visits=6, depth=22.5, fov_radius_deg=60.0)
    snibc = SupernovaIbcPopulation(rate=25000.0, z_max=0.15)
    ag = AfterglowPopulation(rate=10.0, z_max=0.3)
    pmodel = ParametricModel()
    det = DetectionCriteria(min_detections=2, min_bands=1, noiseless=True)

    res = SimulationPipeline(
        survey,
        [snibc, ag],
        {"SNIbc": pmodel, "Afterglow": pmodel},
        det,
        n_transients=150,
        seed=11,
    ).run()

    types = [rs.transient_type for rs in res.rate_summaries]
    assert types == ["SNIbc", "Afterglow"]
    assert res.n_simulated == 300
