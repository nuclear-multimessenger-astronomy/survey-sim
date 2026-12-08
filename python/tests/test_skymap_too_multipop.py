"""Tests for BAYESTAR 3D skymap CDF, skymap <VT> suppression, ToO instrument/inclination wiring, and multi-pop labels/padding."""

import math
import numpy as np
import pytest

from survey_sim import (
    CsmInteractionPopulation,
    DetectionCriteria,
    FixedBu2026KilonovaPopulation,
    FixedMetzgerKilonovaPopulation,
    GwEvent,
    OnAxisGrbPopulation,
    SimulationPipeline,
    Skymap,
    SurveyStore,
    run_too_simulation,
)
from survey_sim.serialization import load_result, save_result


class _InspectingCallbackModel:
    """Deterministic Python callback model that records received parameters (e.g. inclination_EM)."""

    def __init__(self, apparent_mag: float, active_days: float = 5.0):
        self.apparent_mag = float(apparent_mag)
        self.active_days = float(active_days)
        self.apply_host_extinction = False
        self.seen_params = []

    def predict(self, params):
        self.seen_params.append(dict(params))
        t_exp = float(params["_t_exp"])
        times = [float(t) for t in params["_obs_times_mjd"]]
        bands = set(str(b) for b in params["_obs_bands"])
        mags = {
            b: [self.apparent_mag if (0.0 <= (t - t_exp) <= self.active_days) else 99.0 for t in times]
            for b in bands
        }
        return (times, mags)

    def batch_predict(self, params_list):
        return [self.predict(p) for p in params_list]


def _numeric_bayestar_cdf(d_max: float, mu: float, sigma: float) -> float:
    r_num = np.linspace(0.0, d_max, 25_000)
    r_den = np.linspace(0.0, max(mu, 0.0) + 14.0 * sigma + 4.0 * d_max, 60_000)
    u0 = -mu / sigma
    w_num = (r_num ** 2) * np.exp(-0.5 * (((r_num - mu) / sigma) ** 2 - u0 * u0))
    w_den = (r_den ** 2) * np.exp(-0.5 * (((r_den - mu) / sigma) ** 2 - u0 * u0))
    return float(np.trapezoid(w_num, r_num) / np.trapezoid(w_den, r_den))


def test_bayestar_r2_gaussian_coverage_3d_exact_including_negative_distmu():
    """Skymap.coverage_3d & coverage_2d_3d match Singer+2016 Eq. 2 r^2*Normal(mu,sigma) across mu > 0 and mu < 0."""
    nside = 4
    npix = 12 * nside * nside
    prob = [1.0 / npix] * npix
    # Half pixels have positive mu=100, sigma=60; half have negative BAYESTAR mu=-25, sigma=55
    distmu = [100.0 if i < npix // 2 else -25.0 for i in range(npix)]
    distsigma = [60.0 if i < npix // 2 else 55.0 for i in range(npix)]

    skymap = Skymap.from_arrays(nside, prob, distmu=distmu, distsigma=distsigma)
    # Full-sky coverage via wide pointing box
    cov2d = skymap.coverage_2d([180.0], [0.0], 180.0, 90.0)
    assert cov2d.prob_2d == pytest.approx(1.0, abs=1e-9)

    d_max = 100.0
    p3d = cov2d.coverage_3d(skymap, d_max_mpc=d_max)
    expected = 0.5 * _numeric_bayestar_cdf(d_max, 100.0, 60.0) + 0.5 * _numeric_bayestar_cdf(d_max, -25.0, 55.0)
    assert p3d == pytest.approx(expected, abs=1e-5)

    # Pure unweighted Normal(100, 60) at d_max=100 has CDF ~0.50 (while r^2-weighted is 0.233)
    assert _numeric_bayestar_cdf(100.0, 100.0, 60.0) < 0.26


def test_skymap_pipeline_suppresses_spurious_4pi_volumetric_vt():
    """When skymap localization is active, effective_vt_gpc3_yr and detections_total are 0.0 (not 4*pi all-sky)."""
    nside = 8
    npix = 12 * nside * nside
    prob = [0.0] * npix
    target_ra, target_dec = 192.85948, 27.12825  # NGP
    # Place 100% of skymap probability uniformly so we can verify sky+distance override cleanly
    prob = [1.0 / npix] * npix
    distmu = [80.0] * npix
    distsigma = [15.0] * npix
    skymap = Skymap.from_arrays(nside, prob, distmu=distmu, distsigma=distsigma)

    mjds = np.array([60000.1, 60000.6, 60001.1], dtype=np.float64)
    survey = SurveyStore.from_arrays(
        mjds,
        np.full(3, target_ra, dtype=np.float64),
        np.full(3, target_dec, dtype=np.float64),
        np.full(3, 23.0, dtype=np.float64),
        ["g", "r", "g"],
        fov_radius_deg=30.0,
    )
    pop = FixedMetzgerKilonovaPopulation(0.03, 0.25, 0.5, rate=300.0, z_max=0.3)
    det = DetectionCriteria(min_detections=2, min_bands=1, noiseless=True)
    model = _InspectingCallbackModel(apparent_mag=19.0)

    res = SimulationPipeline(
        survey,
        [pop],
        {"Kilonova": model},
        det,
        n_transients=200,
        seed=42,
        skymap=skymap,
        trigger_mjd=60000.0,
    ).run()

    assert res.n_detected > 0
    rs = res.rate_summaries[0]
    assert rs.overall_efficiency == pytest.approx(res.n_detected / 200.0)
    assert rs.effective_vt_gpc3_yr == 0.0
    assert rs.detections_total == 0.0
    assert rs.detections_per_year == 0.0


def test_run_too_simulation_instrument_fov_folded_inclination_and_t0():
    """run_too_simulation wires strategy.instrument() FoV (e.g. ULTRASAT 204 deg^2), folds inclination_EM, and passes t_exp."""
    # Event with inclination = 2.74 rad (~157 deg, back hemisphere > pi/2) and 400 deg^2 localization
    # Under ULTRASAT (fov = 204 deg^2, radius = 8.06 deg), tile_localization tiles at ~12.8 deg spacing,
    # so trigger center is ~6.4 deg from nearest pointing center -> MISSED if default 1.75 deg FoV were used,
    # DETECTED when ULTRASAT's true 8.06 deg FoV is attached!
    ev = GwEvent._from_values(
        simulation_id=1,
        ra=192.85948,
        dec=27.12825,
        distance_mpc=120.0,
        mass1=1.4,
        mass2=1.35,
        inclination=2.74,
        snr=15.0,
        far=1e-3,
        area_90=400.0,
        area_50=120.0,
        dist_mean=120.0,
        dist_std=25.0,
    )
    pop = FixedBu2026KilonovaPopulation(
        log10_mej_dyn=-2.0,
        v_ej_dyn=0.2,
        ye_dyn=0.2,
        log10_mej_wind=-1.5,
        v_ej_wind=0.1,
        ye_wind=0.3,
        inclination_em=0.1,
    )
    # Require fast transient via early_detection_fast_days=0.5 (only passes if explosion_mjd=Some(trigger_mjd) is wired!)
    # while flat constant mag has 0 mag/day slope!
    det = DetectionCriteria(
        min_detections=2,
        min_bands=1,
        require_fast_transient=True,
        early_detection_fast_days=0.5,
        noiseless=True,
    )
    model = _InspectingCallbackModel(apparent_mag=20.0)

    too_res = run_too_simulation(
        [ev],
        "ultrasat",
        pop,
        model,
        det,
        trigger_mjd=60000.0,
    )
    assert too_res.n_events == 1
    assert too_res.n_detected == 1
    assert len(model.seen_params) == 1
    p = model.seen_params[0]
    assert p["inclination"] == pytest.approx(2.74, abs=1e-9)
    expected_folded = math.pi - 2.74
    assert p["inclination_EM"] == pytest.approx(expected_folded, abs=1e-9)
    assert 0.0 <= p["inclination_EM"] <= 0.5 * math.pi


def test_multipop_labels_distinct_models_grids_and_pre_survey_padding(tmp_path):
    """Multiple populations of the same TransientType use distinct models/grids via labels, and padding fixes boundary <VT>."""
    # 20-day survey at NGP covering full sky (fov_radius_deg=180.0) with daily visits
    mjds = np.linspace(60000.0, 60020.0, 41, dtype=np.float64)
    n_obs = len(mjds)
    survey = SurveyStore.from_arrays(
        mjds,
        np.full(n_obs, 192.85948, dtype=np.float64),
        np.full(n_obs, 27.12825, dtype=np.float64),
        np.full(n_obs, 23.0, dtype=np.float64),
        ["r"] * n_obs,
        fov_radius_deg=180.0,
    )

    pop_bns = FixedMetzgerKilonovaPopulation(
        0.03, 0.25, 0.5, rate=50.0, z_max=0.05, host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0
    )
    pop_nsbh = FixedMetzgerKilonovaPopulation(
        0.05, 0.20, 5.0, rate=15.0, z_max=0.08, host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0
    )
    # BNS bright (detected), NSBH faint 28.0 mag (0 detected) -> proves distinct models per label!
    model_bns = _InspectingCallbackModel(apparent_mag=-200.0, active_days=10.0)
    model_nsbh = _InspectingCallbackModel(apparent_mag=28.0, active_days=10.0)
    det = DetectionCriteria(min_detections=2, min_bands=1, min_time_separation_hours=24.0, noiseless=True)

    res_unpadded = SimulationPipeline(
        survey,
        [("BNS_KN", pop_bns), ("NSBH_KN", pop_nsbh)],
        {"BNS_KN": model_bns, "NSBH_KN": model_nsbh},
        det,
        n_transients=2000,
        seed=77,
        pre_survey_padding_days=0.0,
    ).run()

    assert [rs.transient_type for rs in res_unpadded.rate_summaries] == ["BNS_KN", "NSBH_KN"]
    assert res_unpadded.rate_summaries[0].n_detected > 1500
    assert res_unpadded.rate_summaries[1].n_detected == 0
    assert set(res_unpadded.efficiency_grids.keys()) == {"BNS_KN", "NSBH_KN"}
    assert all(eff == 0.0 for _, eff in res_unpadded.efficiency_grids["NSBH_KN"])
    assert any(eff > 0.5 for _, eff in res_unpadded.efficiency_grids["BNS_KN"])

    # Verify save_result / load_result preserves labeled efficiency_grids roundtrip
    out_json = tmp_path / "multipop_result.json"
    save_result(res_unpadded, out_json)
    loaded = load_result(out_json)
    assert loaded.efficiency_grids == res_unpadded.efficiency_grids

    # Boundary padding check: transient is active for 10 days and requires 2 detections >= 1 day apart.
    # On a 20-day survey [60000, 60020]:
    # - Unpadded [60000, 60020] only detects explosions in [60000, 60019] (19 days -> ~5% undercount vs true 28-day window [59991, 60019]!).
    # - With pre_survey_padding_days=15.0 (injecting over [59985, 60020], 35 days), all pre-survey explosions in [59991, 60000]
    #   that remain visible for >=1 day inside [60000, 60020] are captured, increasing <VT> by ~28/19 = 1.47x!
    res_padded = SimulationPipeline(
        survey,
        [("BNS_KN", pop_bns)],
        {"BNS_KN": _InspectingCallbackModel(apparent_mag=-200.0, active_days=10.0)},
        det,
        n_transients=4000,
        seed=77,
        pre_survey_padding_days=15.0,
    ).run()

    vt_unpadded = res_unpadded.rate_summaries[0].effective_vt_gpc3_yr
    vt_padded = res_padded.rate_summaries[0].effective_vt_gpc3_yr
    ratio = vt_padded / vt_unpadded
    assert ratio == pytest.approx(28.0 / 19.0, rel=0.06)


def test_labeled_population_preserves_cosmic_rate_evolution():
    """Labeled TransientPopulation delegates rate_evolution and unbinned <VT> weights identically to unlabeled populations."""
    mjds = np.linspace(60000.0, 60010.0, 11, dtype=np.float64)
    survey = SurveyStore.from_arrays(
        mjds,
        np.full(11, 192.85948, dtype=np.float64),
        np.full(11, 27.12825, dtype=np.float64),
        np.full(11, 24.0, dtype=np.float64),
        ["r"] * 11,
        fov_radius_deg=180.0,
    )
    det = DetectionCriteria(min_detections=2, min_bands=1, min_time_separation_hours=12.0, noiseless=True)
    pop_evolved = CsmInteractionPopulation(rate=250.0, z_max=0.3, peak_abs_mag=-18.0, use_rate_evolution=True)
    pop_flat = CsmInteractionPopulation(rate=250.0, z_max=0.3, peak_abs_mag=-18.0, use_rate_evolution=False)

    res_labeled = SimulationPipeline(
        survey,
        [("CSM_Evolved", pop_evolved), ("CSM_Flat", pop_flat)],
        {
            "CSM_Evolved": _InspectingCallbackModel(apparent_mag=19.0, active_days=8.0),
            "CSM_Flat": _InspectingCallbackModel(apparent_mag=19.0, active_days=8.0),
        },
        det,
        n_transients=1000,
        seed=123,
    ).run()
    res_unlabeled = SimulationPipeline(
        survey,
        [pop_evolved],
        {"CSMInteraction": _InspectingCallbackModel(apparent_mag=19.0, active_days=8.0)},
        det,
        n_transients=1000,
        seed=123,
    ).run()

    vt_evolved_labeled = res_labeled.rate_summaries[0].effective_vt_gpc3_yr
    vt_flat_labeled = res_labeled.rate_summaries[1].effective_vt_gpc3_yr
    vt_evolved_unlabeled = res_unlabeled.rate_summaries[0].effective_vt_gpc3_yr
    assert vt_evolved_labeled == pytest.approx(vt_evolved_unlabeled, rel=1e-12)
    assert vt_evolved_labeled > vt_flat_labeled * 1.4


def test_negative_distmu_skymap_place_instances_and_small_dmax_cdf():
    """Steep negative-DISTMU skymap pixels sample distances without exp underflow and small-d_max CDF avoids cancellation."""
    sm = Skymap.from_arrays(1, [1.0 / 12] * 12, distmu=[-2000.0] * 12, distsigma=[50.0] * 12)
    cov = sm.coverage_2d([180.0], [0.0], 180.0, 90.0)
    assert cov.coverage_3d(sm, d_max_mpc=20.0) == pytest.approx(1.0, abs=1e-4)

    # Small d_max << sigma CDF check (previously suffered 53.8% cancellation error at d_max=0.001, mu=100, sigma=60)
    sm_broad = Skymap.from_arrays(1, [1.0 / 12] * 12, distmu=[100.0] * 12, distsigma=[60.0] * 12)
    cov_broad = sm_broad.coverage_2d([180.0], [0.0], 180.0, 90.0)
    got_small = cov_broad.coverage_3d(sm_broad, d_max_mpc=0.001)
    ref_small = _numeric_bayestar_cdf(0.001, 100.0, 60.0)
    assert got_small == pytest.approx(ref_small, rel=1e-6)

    mjds = np.array([60000.1, 60000.5], dtype=np.float64)
    survey = SurveyStore.from_arrays(
        mjds,
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([26.0, 26.0], dtype=np.float64),
        ["r", "r"],
        fov_radius_deg=180.0,
    )
    pop = FixedMetzgerKilonovaPopulation(0.03, 0.25, 0.5, rate=300.0, z_max=0.5)
    det = DetectionCriteria(min_detections=2, min_bands=1, noiseless=True)
    res = SimulationPipeline(
        survey,
        [pop],
        {"Kilonova": _InspectingCallbackModel(apparent_mag=18.0)},
        det,
        n_transients=30,
        skymap=sm,
        trigger_mjd=60000.0,
    ).run(include_undetected=True)
    all_sources = list(res.sources()) + list(res.undetected_sources)
    assert len(all_sources) == 30
    assert res.n_detected >= 28
    assert all(0.0 < s.z < 0.01 for s in all_sources)


def test_label_collision_dedup_padding_validation_and_labeled_grb_catalog_padding(tmp_path):
    """Explicit suffixed labels never collide/overwrite efficiency_grids, non-finite padding raises ValueError, and catalog GRBs support labels + padding."""
    mjds = np.array([60000.0, 60001.0], dtype=np.float64)
    survey = SurveyStore.from_arrays(
        mjds,
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([24.0, 24.0], dtype=np.float64),
        ["r", "r"],
        fov_radius_deg=180.0,
    )
    pop = FixedMetzgerKilonovaPopulation(0.03, 0.25, 0.5, rate=50.0, z_max=0.05)
    det = DetectionCriteria(min_detections=1, min_bands=1, noiseless=True)
    model = _InspectingCallbackModel(apparent_mag=18.0, active_days=6.0)

    # Non-finite pre_survey_padding_days must raise ValueError instead of producing NaN <VT>
    with pytest.raises(ValueError, match="pre_survey_padding_days must be finite"):
        SimulationPipeline(survey, [pop], {"Kilonova": model}, det, n_transients=10, pre_survey_padding_days=float("inf"))
    with pytest.raises(ValueError, match="pre_survey_padding_days must be finite"):
        SimulationPipeline(survey, [pop], {"Kilonova": model}, det, n_transients=10, pre_survey_padding_days=float("nan"))

    # Empty SurveyStore with padding must stay finite and non-NaN
    empty_survey = SurveyStore.from_arrays(
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        [],
    )
    res_empty = SimulationPipeline(
        empty_survey, [pop], {"Kilonova": model}, det, n_transients=10, pre_survey_padding_days=5.0
    ).run()
    assert res_empty.rate_summaries[0].effective_vt_gpc3_yr == 0.0
    assert res_empty.rate_summaries[0].detections_total == 0.0
    assert res_empty.rate_summaries[0].survey_duration_years == 0.0

    # Collision avoidance when an explicit label matches an auto-suffixed name ("Kilonova_2")
    res_coll = SimulationPipeline(
        survey,
        [pop, ("Kilonova_2", pop), pop],
        {"Kilonova": model, "Kilonova_2": model},
        det,
        n_transients=20,
    ).run()
    assert [r.transient_type for r in res_coll.rate_summaries] == ["Kilonova", "Kilonova_2", "Kilonova_3"]
    assert set(res_coll.efficiency_grids.keys()) == {"Kilonova", "Kilonova_2", "Kilonova_3"}

    # Labeled catalog-sampled OnAxisGrbPopulation + pre_survey_padding_days > 0
    csv_file = tmp_path / "grb_cat.csv"
    csv_file.write_text(
        "z,d_L,Eiso,Gamma_0,thv,logn0,logepse,logepsB,logthc,p,av,p_rvs,logepse_rvs,logepsB_rvs,detectable,peak_mag,Swift_flux,Fermi_flux\n"
        "0.2,9.0e26,1e52,100.0,0.05,-1.0,-1.0,-2.0,-1.0,2.3,0.0,2.3,-1.0,-2.0,True,18.0,1e-7,1e-7\n"
        "0.4,2.0e27,1e52,100.0,0.05,-1.0,-1.0,-2.0,-1.0,2.3,0.0,2.3,-1.0,-2.0,True,18.0,1e-7,1e-7\n"
    )
    grb_pop = OnAxisGrbPopulation(str(csv_file), rate=1.0, z_max=1.0)
    res_grb_0 = SimulationPipeline(
        survey,
        [("OnAxis_GRB", grb_pop)],
        {"OnAxis_GRB": _InspectingCallbackModel(apparent_mag=18.0, active_days=6.0)},
        det,
        n_transients=300,
        seed=17,
        pre_survey_padding_days=0.0,
    ).run()
    res_grb_pad = SimulationPipeline(
        survey,
        [("OnAxis_GRB", grb_pop)],
        {"OnAxis_GRB": _InspectingCallbackModel(apparent_mag=18.0, active_days=6.0)},
        det,
        n_transients=300,
        seed=17,
        pre_survey_padding_days=5.0,
    ).run()
    assert "OnAxis_GRB" in res_grb_pad.efficiency_grids
    assert res_grb_pad.rate_summaries[0].effective_vt_gpc3_yr > res_grb_0.rate_summaries[0].effective_vt_gpc3_yr * 4.0
