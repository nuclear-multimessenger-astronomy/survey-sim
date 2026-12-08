import math
import numpy as np

from survey_sim import (
    CsmInteractionPopulation,
    DetectionCriteria,
    FixedMetzgerKilonovaPopulation,
    MetzgerKNModel,
    ParametricModel,
    SimulationPipeline,
    SurveyStore,
    TdeRateForecast,
    blackbody_k_correction,
)


def test_hogg2002_blackbody_k_correction_python_binding():
    """Python blackbody_k_correction must match Hogg et al. (2002, Eq. 13) AB integral."""
    k_z0 = blackbody_k_correction(0.0, 30000.0, 476.0, 152.0)
    k_z05 = blackbody_k_correction(0.5, 30000.0, 476.0, 152.0)
    k_z10 = blackbody_k_correction(1.0, 30000.0, 476.0, 152.0)
    assert abs(k_z0) < 1e-12
    assert math.isclose(k_z05, -0.9801, abs_tol=0.01)
    assert math.isclose(k_z10, -1.5563, abs_tol=0.01)


def test_karmen2026_tde_rate_forecast_presets_and_tabulated_bhmf():
    """Verify TdeRateForecast reproduces Karmen et al. (2026, Table 1) benchmarks."""
    forecast = TdeRateForecast(temperature_k=0.0, n_mc=100, seed=42)
    rubin_ill = forecast.compute_rate("rubin", bhmf_model="illustris")
    rubin_sh = forecast.compute_rate("rubin", bhmf_model="shankar")
    roman_wide_ill = forecast.compute_rate("roman_wide", bhmf_model="illustris")
    roman_deep_sh = forecast.compute_rate("roman_deep", bhmf_model="shankar")
    rubin_tab = forecast.compute_rate("rubin", bhmf_model="illustris_tabulated")

    # Karmen et al. (2026) Table 1 targets: Rubin Illustris ~26,873, Shankar ~13,803;
    # Roman Wide Illustris ~72.35; Roman Deep Shankar ~14.21
    assert 20000.0 < rubin_ill["N_median"] < 35000.0
    assert 10000.0 < rubin_sh["N_median"] < 22000.0
    assert rubin_sh["N_median"] < rubin_ill["N_median"]
    assert 40.0 < roman_wide_ill["N_median"] < 110.0
    assert 6.0 < roman_deep_sh["N_median"] < 25.0
    assert rubin_tab["N_median"] > 15000.0


def test_metzger_multishell_at2017gfo_peak_brightness_in_pipeline():
    """AT2017gfo-like BNS ejecta at z ~ 0.01 (40 Mpc) must peak near r ~ 17-18 mag, not 9 mag."""
    mjds = np.array([60000.5, 60001.0, 60002.0], dtype=np.float64)
    ras = np.full(3, 192.85948, dtype=np.float64)
    decs = np.full(3, 27.12825, dtype=np.float64)
    depths = np.full(3, 24.0, dtype=np.float64)
    survey = SurveyStore.from_arrays(mjds, ras, decs, depths, ["r", "r", "r"], 16, 180.0)

    pop = FixedMetzgerKilonovaPopulation(
        mej=0.02,
        vej=0.15,
        kappa=1.0,
        rate=100.0,
        z_max=0.012,
        host_av_mean=0.0,
        host_av_std=0.0,
    )
    det = DetectionCriteria(min_detections=1, min_bands=1, noiseless=True)
    res = SimulationPipeline(
        survey,
        [pop],
        {"Kilonova": MetzgerKNModel()},
        det,
        n_transients=40,
        seed=7,
        trigger_mjd=60000.0,
    ).run()

    assert res.n_detected > 0
    # Find an event near z ~ 0.008-0.012 (~35-55 Mpc)
    candidates = [s for s in res.sources() if s.z >= 0.007 and s.mw_extinction_av < 0.2]
    assert candidates, "expected at least one high-latitude source near z ~ 0.01"
    peak_r = min(candidates[0].model_mags)
    assert 15.0 <= peak_r <= 20.0, f"unexpected AT2017gfo-scale r-band mag {peak_r}"


def test_csm_cosmic_sfr_rate_evolution_scales_unbinned_vt():
    """CsmInteractionPopulation unbinned Horvitz-Thompson <VT> must reflect Madau & Dickinson (2014) SFR R(z)/R(0)."""
    mjds = np.linspace(60000.0, 60365.25, 130, dtype=np.float64)
    ras = np.zeros(len(mjds), dtype=np.float64)
    decs = np.zeros(len(mjds), dtype=np.float64)
    depths = np.full(len(mjds), 30.0, dtype=np.float64)
    survey = SurveyStore.from_arrays(mjds, ras, decs, depths, ["r"] * len(mjds), 16, 180.0)
    det = DetectionCriteria(min_detections=1, min_bands=1, min_per_band=1, noiseless=True)

    pop_evolved = CsmInteractionPopulation(rate=250.0, z_max=0.4, peak_abs_mag=-19.0, use_rate_evolution=True)
    pop_flat = CsmInteractionPopulation(rate=250.0, z_max=0.4, peak_abs_mag=-19.0, use_rate_evolution=False)

    res_ev = SimulationPipeline(
        survey,
        [pop_evolved],
        {"CSMInteraction": ParametricModel()},
        det,
        n_transients=800,
        seed=123,
    ).run()
    res_fl = SimulationPipeline(
        survey,
        [pop_flat],
        {"CSMInteraction": ParametricModel()},
        det,
        n_transients=800,
        seed=123,
    ).run()

    vt_ev = res_ev.rate_summaries[0].effective_vt_gpc3_yr
    vt_fl = res_fl.rate_summaries[0].effective_vt_gpc3_yr
    # At z <= 0.4, volume-weighted mean Madau & Dickinson (2014) SFR factor (1 + z)^2.7 / ... is ~1.95x > 1.
    ratio = vt_ev / vt_fl
    assert 1.75 < ratio < 2.15, f"expected evolved CSM <VT> ratio ~1.95x flat <VT>, got {ratio:.3f}"


def test_metzger_evaluate_abs_mags_physical_scale():
    kn = MetzgerKNModel()
    mags = kn.evaluate_abs_mags(0.04, 0.20, 1.0, [0.5, 1.0, 2.0])
    assert set(mags.keys()) == {"g", "r", "i"}
    for band in ("g", "r", "i"):
        assert len(mags[band]) == 3
        peak = min(mags[band])
        assert -17.0 < peak < -15.0, f"Unphysical abs mag peak in {band}: {peak:.2f}"
