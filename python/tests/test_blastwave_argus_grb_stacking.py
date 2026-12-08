"""Tests for Blastwave multi-band indexing/interpolation, Argus tile FoV, GRB rates, and independent stacking."""

import numpy as np
import pytest

from survey_sim import (
    BlastwaveModel,
    DetectionCriteria,
    FixedMetzgerKilonovaPopulation,
    OnAxisGrbPopulation,
    SimulationPipeline,
    SurveyStore,
)


class _FixedWindowCallbackModel:
    """Deterministic constant-mag post-explosion window model for testing stacking semantics."""

    def __init__(self, apparent_mag: float, duration_days: float):
        self.apparent_mag = float(apparent_mag)
        self.duration_days = float(duration_days)
        self.apply_host_extinction = False

    def batch_predict(self, params_list):
        results = []
        for p in params_list:
            t_exp = float(p["_t_exp"])
            times = [float(t) for t in p["_obs_times_mjd"]]
            bands = set(str(b) for b in p["_obs_bands"])
            mags = {}
            for b in bands:
                mags[b] = [
                    self.apparent_mag if (0.0 <= (t - t_exp) <= self.duration_days) else 99.0
                    for t in times
                ]
            results.append((times, mags))
        return results


def test_blastwave_default_ugrizy_and_multiband_pipeline_alignment(tmp_path):
    """BlastwaveModel defaults to ugrizy frequencies, aligns multi-band indices, and handles >128 EATS epochs."""
    bw = BlastwaveModel()
    params = {
        "Eiso": 1e52,
        "Gamma_0": 150.0,
        "theta_v": 0.01,
        "logthc": -1.0,
        "logn0": -1.0,
        "logepse": -1.0,
        "logepsB": -2.0,
        "p": 2.3,
        "av": 0.25,
        "p_rvs": 2.3,
        "logepse_rvs": -1.0,
        "logepsB_rvs": -2.0,
    }
    for band in ("u", "g", "r", "i", "z", "y"):
        fluxes = bw.evaluate_flux(params, z=0.3, d_l_mpc=1550.0, times_s=[300.0, 3600.0], band=band)
        assert len(fluxes) == 2
        assert all(np.isfinite(f) and f > 0.0 for f in fluxes)

    # End-to-end multi-band (g, r, i) + >128-epoch EATS log-flux interpolation in SimulationPipeline
    grb_csv = tmp_path / "grb_cat.csv"
    grb_csv.write_text(
        "z,d_L,Eiso,Gamma_0,thv,logn0,logepse,logepsB,logthc,p,av,p_rvs,logepse_rvs,logepsB_rvs,detectable,peak_mag,Swift_flux,Fermi_flux\n"
        "0.2,3.09e27,2e52,150.0,0.01,-1.0,-1.0,-2.0,-1.0,2.3,0.15,2.3,-1.0,-2.0,True,17.0,1e-7,1e-7\n"
        "2.5,6.50e28,1e51,80.0,0.01,-2.0,-1.5,-3.0,-1.0,2.4,0.15,2.4,-1.5,-3.0,False,26.5,1e-9,1e-9\n"
    )
    # 160 interleaved g/r/i observations (>128 per band when scaled or across multi-band) at fixed sky pos
    n_per_band = 140
    mjds = []
    bands = []
    for k in range(n_per_band):
        t = 60000.05 + k * 0.005
        for b in ("g", "r", "i"):
            mjds.append(t)
            bands.append(b)
    n_obs = len(mjds)
    survey = SurveyStore.from_arrays(
        np.array(mjds, dtype=np.float64),
        np.full(n_obs, 180.0, dtype=np.float64),
        np.full(n_obs, 30.0, dtype=np.float64),
        np.full(n_obs, 23.5, dtype=np.float64),
        bands,
        fov_radius_deg=2.0,
    )

    pop = OnAxisGrbPopulation(
        str(grb_csv),
        rate=1.6,
        z_max=3.0,
        fixed_coord=(180.0, 30.0),
    )
    criteria = DetectionCriteria(
        min_detections=6,
        min_bands=3,
        min_per_band=2,
        noiseless=True,
    )
    pipe = SimulationPipeline(
        survey,
        [pop],
        {"Afterglow": bw},
        criteria,
        n_transients=2,
        seed=7,
        trigger_mjd=60000.0,
    )
    res = pipe.run()

    # Verify multi-band detection (g, r, i all populated at matching global indices)
    assert res.n_detected == 2
    src0 = res.get_source(0)
    _, _, _, bands0 = src0.photometry()
    assert set(bands0) == {"g", "r", "i"}

    # Verify OnAxisGrbPopulation volumetric_rate scales by n_eligible / n_total = 1 / 2 = 0.5 -> 0.8
    assert len(res.rate_summaries) == 1
    assert res.rate_summaries[0].volumetric_rate == pytest.approx(0.8, rel=1e-9)


def test_argus_single_tile_fov_containment_and_override(tmp_path):
    """SurveyStore.from_argus_csv uses 1.68 deg per-tile FoV (Law+2022) and accepts fov_radius_deg override."""
    # Place pointing at (120.0, 20.0); under 1.68 deg single-tile FoV (8.87 deg^2),
    # isotropic all-sky injections only overlap ~8.87 / 41253 = 2.15e-4 of sky (vs ~19.4% under old 50.5 deg / 8000 deg^2!).
    csv_path = tmp_path / "argus_pointings.csv"
    csv_path.write_text(
        "expMJD,_ra,_dec,filter,fiveSigmaDepth\n"
        "60000.1,120.0,20.0,argus_g,23.5\n"
        "60000.3,120.0,20.0,argus_g,23.5\n"
    )
    csv_store = SurveyStore.from_argus_csv(str(csv_path))

    pop = FixedMetzgerKilonovaPopulation(0.03, 0.25, 0.5, rate=100.0, z_max=0.02)
    criteria = DetectionCriteria(min_detections=2, min_bands=1, noiseless=True)
    model = _FixedWindowCallbackModel(apparent_mag=18.0, duration_days=2.0)
    pipe = SimulationPipeline(
        csv_store,
        [pop],
        {"Kilonova": model},
        criteria,
        n_transients=2000,
        seed=123,
        trigger_mjd=60000.0,
    )
    res = pipe.run()
    assert res.n_detected <= 5

    # Explicit fov_radius_deg override (e.g. 30 deg -> ~6.7% of sky -> ~33/500 detections)
    wide_store = SurveyStore.from_argus_csv(str(csv_path), fov_radius_deg=30.0)
    res_wide = SimulationPipeline(
        wide_store,
        [pop],
        {"Kilonova": model},
        criteria,
        n_transients=500,
        seed=123,
        trigger_mjd=60000.0,
    ).run()
    assert res_wide.n_detected >= 15


def test_stacking_excludes_pre_explosion_frames_and_prevents_multi_window_double_counting():
    """Pre-explosion frames must not enter co-add bins, and multi-window stacks must not double-count one burst."""
    t_exp = 60000.5000
    sec_day = 1.0 / 86400.0

    # Build 100 pre-explosion 1-s exposures right before t_exp + 100 post-explosion exposures in ONE 15-min burst
    pre_mjds = [t_exp - (101 - k) * sec_day for k in range(100)]
    burst1_mjds = [t_exp + (k + 1) * sec_day for k in range(100)]
    mjds_one_burst = np.array(pre_mjds + burst1_mjds, dtype=np.float64)
    n1 = len(mjds_one_burst)

    # Place pointing near NGP (low MW extinction A_g < 0.05 mag) with 30 deg FoV (~6.7% of sky)
    ra_ngp, dec_ngp = 192.85948, 27.12825
    survey_one_burst = SurveyStore.from_arrays(
        mjds_one_burst,
        np.full(n1, ra_ngp, dtype=np.float64),
        np.full(n1, dec_ngp, dtype=np.float64),
        np.full(n1, 18.0, dtype=np.float64),  # raw 5-sigma depth = 18.0; 100-frame stack 5-sigma depth = 20.5
        ["g"] * n1,
        fov_radius_deg=30.0,
    )

    pop = FixedMetzgerKilonovaPopulation(
        0.03, 0.25, 0.5, rate=100.0, z_max=0.05, host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0
    )
    # Transient mag = 19.5: fainter than single-frame 18.0 (raw SNR = 1.25 < 5), brighter than 100-frame stack 20.5 (stack SNR = 12.5 >= 5)
    # Active for 0.5 days; with ONLY ONE post-explosion burst and min_detections=2, neither 900s nor 3600s has 2 epochs!
    model = _FixedWindowCallbackModel(apparent_mag=19.5, duration_days=0.5)
    criteria = DetectionCriteria(
        min_detections=2,
        min_bands=1,
        min_per_band=1,
        noiseless=True,
        stack_windows_s=[900.0, 3600.0],
    )
    pipe_one = SimulationPipeline(
        survey_one_burst,
        [pop],
        {"Kilonova": model},
        criteria,
        n_transients=150,
        seed=99,
        stack_windows_s=[900.0, 3600.0],
        trigger_mjd=t_exp,
    )
    res_one = pipe_one.run()
    assert res_one.n_detected == 0, (
        "Single post-explosion burst must not be double-counted across 900s + 3600s windows or pre-explosion bins"
    )

    # Now add a SECOND post-explosion 100-frame burst 2 hours later: 900s and 3600s each see 2 independent epochs!
    burst2_mjds = [t_exp + 2.0 / 24.0 + (k + 1) * sec_day for k in range(100)]
    mjds_two_bursts = np.array(pre_mjds + burst1_mjds + burst2_mjds, dtype=np.float64)
    n2 = len(mjds_two_bursts)
    survey_two_bursts = SurveyStore.from_arrays(
        mjds_two_bursts,
        np.full(n2, ra_ngp, dtype=np.float64),
        np.full(n2, dec_ngp, dtype=np.float64),
        np.full(n2, 18.0, dtype=np.float64),
        ["g"] * n2,
        fov_radius_deg=30.0,
    )
    pipe_two = SimulationPipeline(
        survey_two_bursts,
        [pop],
        {"Kilonova": model},
        criteria,
        n_transients=150,
        seed=99,
        stack_windows_s=[900.0, 3600.0],
        trigger_mjd=t_exp,
    )
    res_two = pipe_two.run()
    assert res_two.n_detected >= 3
    # Photometry comes from a single winning timescale (2 stacked epochs, NOT 4 concatenated epochs)
    # and observed stacked mag equals post-extinction model_mags (uncorrupted by the 100 pre-explosion frames!)
    src = res_two.get_source(0)
    _, obs_mags, _, _ = src.photometry()
    assert len(obs_mags) == 2
    assert list(obs_mags) == pytest.approx(list(src.model_mags), abs=1e-6)
