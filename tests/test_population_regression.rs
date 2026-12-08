use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lightcurve_fitting::SviModelName;
use rand::rngs::SmallRng;
use rand::SeedableRng;

use survey_sim::efficiency::tde::BhmfModel;
use survey_sim::lightcurve::blastwave_model::BlastwaveModel;
use survey_sim::lightcurve::cosmology::{
    extinction_in_band, host_extinction_in_band, k_correction_bolometric,
};
use survey_sim::lightcurve::parametric::ParametricModel;
use survey_sim::lightcurve::LightcurveModel;
use survey_sim::population::generator::{
    AfterglowPopulation, CsmInteractionPopulation, FbotPopulation, FixedMetzgerKilonovaPopulation,
    KilonovaPopulation, ShockedCocoonPopulation, SupernovaIIPopulation, SupernovaIIbPopulation,
    SupernovaIaPopulation, SupernovaIaxPopulation, SupernovaIbcPopulation, TdePopulation,
};
use survey_sim::population::grb::{
    GrbCatalog, GrbPopulation, OffAxisGrbPopulation, OnAxisGrbPopulation,
};
use survey_sim::population::PopulationGenerator;
use survey_sim::types::{Band, Cosmology, SkyCoord, TransientInstance, TransientType};

const BANDS: &[&str] = &["g", "r", "i", "z"];

fn default_color_model(model_override: Option<SviModelName>) -> ParametricModel {
    let mut model = ParametricModel::new()
        .with_color_offset("g", 0.35)
        .with_color_offset("r", 0.0)
        .with_color_offset("i", -0.20)
        .with_color_offset("z", -0.35);
    if let Some(m) = model_override {
        model = model.with_model(m);
    }
    model
}

fn evaluate_multiband_grid(
    model: &dyn LightcurveModel,
    inst: &TransientInstance,
    max_phase: f64,
    step_rest_days: f64,
    band_names: &[&str],
) -> (Vec<f64>, HashMap<String, Vec<f64>>) {
    let n = (max_phase / step_rest_days).floor() as usize;
    let rest_times: Vec<f64> = (0..=n).map(|k| k as f64 * step_rest_days).collect();
    let mjd_grid: Vec<f64> = rest_times
        .iter()
        .map(|&t_rest| inst.t_exp + t_rest * (1.0 + inst.z))
        .collect();
    let bands: Vec<Band> = band_names.iter().map(|b| Band::new(b)).collect();
    let padded_bands: Vec<Band> = (0..mjd_grid.len())
        .map(|i| bands[i % bands.len()].clone())
        .collect();
    let eval = model
        .evaluate(inst, &mjd_grid, &padded_bands)
        .expect("lightcurve evaluation should succeed");
    (rest_times, eval.apparent_mags)
}

#[derive(Debug, Clone, Copy)]
struct CurveMetrics {
    m_pk: f64,
    k_pk: usize,
    t_pk: f64,
    t_half_rise: f64,
    t_half_fade: f64,
    m_onset: f64,
    reached_half_fade: bool,
}

fn measure_curve(rest_times: &[f64], mags: &[f64]) -> CurveMetrics {
    let (k_pk, m_pk) = mags
        .iter()
        .enumerate()
        .fold((0usize, f64::INFINITY), |acc, (k, &m)| {
            if m < acc.1 {
                (k, m)
            } else {
                acc
            }
        });
    let half_mag = m_pk + 2.5 * 2.0_f64.log10();
    let k_rise = (0..k_pk).rev().find(|&k| mags[k] > half_mag).unwrap_or(0);
    let k_fade_opt = (k_pk..mags.len()).find(|&k| mags[k] > half_mag);
    let k_fade = k_fade_opt.unwrap_or(mags.len() - 1);
    CurveMetrics {
        m_pk,
        k_pk,
        t_pk: rest_times[k_pk],
        t_half_rise: rest_times[k_pk] - rest_times[k_rise],
        t_half_fade: rest_times[k_fade] - rest_times[k_pk],
        m_onset: mags[0],
        reached_half_fade: k_fade_opt.is_some(),
    }
}

fn expected_peak_mag(model: &ParametricModel, inst: &TransientInstance, band: &str) -> f64 {
    let mu = if inst.d_l > 0.0 {
        5.0 * (inst.d_l * 1e6 / 10.0).log10()
    } else {
        0.0
    };
    let k_corr = k_correction_bolometric(inst.z);
    let mw_ext = extinction_in_band(inst.mw_extinction_av, band);
    let host_ext = host_extinction_in_band(inst.host_extinction_av, band, inst.z);
    let color = model.color_offsets.get(band).copied().unwrap_or(0.0);
    inst.peak_abs_mag + mu + k_corr + mw_ext + host_ext + color
}

fn assert_no_nan_inf_or_bright_cliff(name: &str, band: &str, mags: &[f64], m_pk: f64) {
    assert!(
        mags.iter().all(|m| m.is_finite()),
        "{name} [{band}]: encountered non-finite magnitude"
    );
    // A jump to 99.0 sentinel from within 10 mag of peak inside the active window
    // indicates a flux zero-crossing bug (distinct from benign f64 underflow >10 mag below peak).
    for k in 1..mags.len().saturating_sub(1) {
        if mags[k] >= 99.0 && mags[k - 1] < m_pk + 10.0 {
            panic!(
                "{name} [{band}]: unphysical 99.0 sentinel cliff at index {k} (prev={:.2}, peak={:.2})",
                mags[k - 1],
                m_pk
            );
        }
    }
}

struct ClassSpec {
    name: &'static str,
    model_override: Option<SviModelName>,
    step_rest_days: f64,
    t_pk_bounds: (f64, f64),
    t_half_fade_bounds: (f64, f64),
    /// Minimum required faintness at t=0 relative to peak (None if model can have t0 <= 0).
    min_onset_delta_mag: Option<f64>,
    /// Whether the model normalizes peak flux to 1.0 (Bazin, Villar).
    exact_peak_normalized: bool,
    /// Minimum number of distinct (t_pk, t_half_fade) shapes expected in the ensemble.
    min_distinct_shapes: usize,
}

fn run_parametric_class_regression(
    pop: &dyn PopulationGenerator,
    spec: &ClassSpec,
    n_instances: usize,
    seed: u64,
) -> Vec<TransientInstance> {
    let model = default_color_model(spec.model_override);
    let mut rng = SmallRng::seed_from_u64(seed);
    let instances = pop.generate(n_instances, &mut rng);
    assert_eq!(instances.len(), n_instances, "{}: wrong instance count", spec.name);

    let mut distinct_shapes: HashSet<(i64, i64)> = HashSet::new();

    for (idx, inst) in instances.iter().enumerate() {
        let max_phase = model.max_phase_days_for_instance(inst);
        let (rest_times, mags_by_band) =
            evaluate_multiband_grid(&model, inst, max_phase, spec.step_rest_days, BANDS);

        // Check pre-explosion & post-max_phase sentinel behavior on one representative instance.
        if idx == 0 {
            let sentinel_times = [
                inst.t_exp - 5.0 * (1.0 + inst.z),
                inst.t_exp + (max_phase + 5.0) * (1.0 + inst.z),
            ];
            let sentinel_bands = [Band::new("r"), Band::new("r")];
            let sentinel_eval = model
                .evaluate(inst, &sentinel_times, &sentinel_bands)
                .expect("sentinel evaluation");
            assert_eq!(
                sentinel_eval.apparent_mags["r"],
                vec![99.0, 99.0],
                "{}: out-of-window times must return 99.0",
                spec.name
            );
        }

        let r_mags = &mags_by_band["r"];
        let r_metrics = measure_curve(&rest_times, r_mags);
        distinct_shapes.insert((
            (r_metrics.t_pk * 100.0).round() as i64,
            (r_metrics.t_half_fade * 100.0).round() as i64,
        ));

        for &band in BANDS {
            let mags = &mags_by_band[band];
            let metrics = measure_curve(&rest_times, mags);
            assert_no_nan_inf_or_bright_cliff(spec.name, band, mags, metrics.m_pk);

            let exp_pk = expected_peak_mag(&model, inst, band);
            if spec.exact_peak_normalized {
                assert!(
                    (metrics.m_pk - exp_pk).abs() < 0.02,
                    "{} [{}] inst {idx}: peak mag {:.4} vs expected {:.4}",
                    spec.name,
                    band,
                    metrics.m_pk,
                    exp_pk
                );
            } else {
                assert!(
                    (metrics.m_pk - exp_pk).abs() < 1.2,
                    "{} [{}] inst {idx}: unnormalized peak mag {:.4} too far from {:.4}",
                    spec.name,
                    band,
                    metrics.m_pk,
                    exp_pk
                );
            }

            // Multi-band color + extinction consistency against r-band at peak index.
            let expected_color_diff = (model.color_offsets[band] - model.color_offsets["r"])
                + (extinction_in_band(inst.mw_extinction_av, band)
                    - extinction_in_band(inst.mw_extinction_av, "r"))
                + (host_extinction_in_band(inst.host_extinction_av, band, inst.z)
                    - host_extinction_in_band(inst.host_extinction_av, "r", inst.z));
            let actual_color_diff = mags[r_metrics.k_pk] - r_mags[r_metrics.k_pk];
            assert!(
                (actual_color_diff - expected_color_diff).abs() < 1e-9,
                "{} [{}] inst {idx}: color diff {:.6} != expected {:.6}",
                spec.name,
                band,
                actual_color_diff,
                expected_color_diff
            );
        }

        // Rise time & half-light fade timescale bounds in rest frame.
        assert!(
            r_metrics.t_pk >= spec.t_pk_bounds.0 && r_metrics.t_pk <= spec.t_pk_bounds.1,
            "{} inst {idx}: t_pk={:.3} outside [{:.3}, {:.3}]",
            spec.name,
            r_metrics.t_pk,
            spec.t_pk_bounds.0,
            spec.t_pk_bounds.1
        );
        if r_metrics.reached_half_fade {
            assert!(
                r_metrics.t_half_fade >= spec.t_half_fade_bounds.0
                    && r_metrics.t_half_fade <= spec.t_half_fade_bounds.1,
                "{} inst {idx}: t_half_fade={:.3} outside [{:.3}, {:.3}]",
                spec.name,
                r_metrics.t_half_fade,
                spec.t_half_fade_bounds.0,
                spec.t_half_fade_bounds.1
            );
        }

        // Faint onset check (no t=0 peak blowup).
        let exp_r_pk = expected_peak_mag(&model, inst, "r");
        assert!(
            r_metrics.m_onset >= exp_r_pk - 0.5,
            "{} inst {idx}: t=0 onset mag {:.3} blew up brighter than expected peak {:.3}",
            spec.name,
            r_metrics.m_onset,
            exp_r_pk
        );
        if let Some(min_delta) = spec.min_onset_delta_mag {
            assert!(
                r_metrics.m_onset - r_metrics.m_pk >= min_delta,
                "{} inst {idx}: onset only {:.3} mag fainter than peak (expected >= {:.3})",
                spec.name,
                r_metrics.m_onset - r_metrics.m_pk,
                min_delta
            );
        }
    }

    assert!(
        distinct_shapes.len() >= spec.min_distinct_shapes,
        "{}: degenerate light-curve shapes ({} distinct, expected >= {})",
        spec.name,
        distinct_shapes.len(),
        spec.min_distinct_shapes
    );

    // Exact cosmological scaling check on a clean zero-extinction instance at z_lo vs z_hi.
    let cosmo = Cosmology::default();
    let z_lo = 0.03;
    let z_hi = 0.60;
    let mut inst_lo = instances[0].clone();
    inst_lo.z = z_lo;
    inst_lo.d_l = cosmo.luminosity_distance(z_lo);
    inst_lo.mw_extinction_av = 0.0;
    inst_lo.host_extinction_av = 0.0;

    let mut inst_hi = inst_lo.clone();
    inst_hi.z = z_hi;
    inst_hi.d_l = cosmo.luminosity_distance(z_hi);

    let max_phase_z = model.max_phase_days_for_instance(&inst_lo);
    let (rest_lo, mags_lo) =
        evaluate_multiband_grid(&model, &inst_lo, max_phase_z, spec.step_rest_days, &["r"]);
    let (rest_hi, mags_hi) =
        evaluate_multiband_grid(&model, &inst_hi, max_phase_z, spec.step_rest_days, &["r"]);

    let met_lo = measure_curve(&rest_lo, &mags_lo["r"]);
    let met_hi = measure_curve(&rest_hi, &mags_hi["r"]);

    // Rest-frame t_pk, t_half_rise, and t_half_fade recovered from observer-frame MJD / (1 + z) must match.
    assert!(
        (met_lo.t_pk - met_hi.t_pk).abs() <= spec.step_rest_days * 1.5,
        "{}: time dilation mismatch t_pk(z={z_lo})={:.3} vs t_pk(z={z_hi})={:.3}",
        spec.name,
        met_lo.t_pk,
        met_hi.t_pk
    );
    assert!(
        (met_lo.t_half_rise - met_hi.t_half_rise).abs() <= spec.step_rest_days * 1.5,
        "{}: time dilation mismatch t_half_rise(z={z_lo})={:.3} vs t_half_rise(z={z_hi})={:.3}",
        spec.name,
        met_lo.t_half_rise,
        met_hi.t_half_rise
    );
    assert!(
        (met_lo.t_half_fade - met_hi.t_half_fade).abs() <= spec.step_rest_days * 1.5,
        "{}: time dilation mismatch t_half_fade(z={z_lo})={:.3} vs t_half_fade(z={z_hi})={:.3}",
        spec.name,
        met_lo.t_half_fade,
        met_hi.t_half_fade
    );

    let expected_dm = (cosmo.distance_modulus(z_hi) + k_correction_bolometric(z_hi))
        - (cosmo.distance_modulus(z_lo) + k_correction_bolometric(z_lo));
    let actual_dm = met_hi.m_pk - met_lo.m_pk;
    assert!(
        (actual_dm - expected_dm).abs() < 1e-6,
        "{}: cosmological mag scaling {:.6} != expected {:.6}",
        spec.name,
        actual_dm,
        expected_dm
    );

    instances
}

#[test]
fn regression_sn_ia_bazin() {
    let pop = SupernovaIaPopulation::new(30_000.0, 0.8, -19.3, 60000.0, 60100.0);
    run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "SNIa(Bazin)",
            model_override: None,
            step_rest_days: 0.1,
            t_pk_bounds: (14.0, 27.0),
            t_half_fade_bounds: (12.0, 40.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 20,
        },
        40,
        101,
    );
}

#[test]
fn regression_sn_ia_villar() {
    let pop = SupernovaIaPopulation::new(30_000.0, 0.8, -19.3, 60000.0, 60100.0);
    run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "SNIa(Villar)",
            model_override: Some(SviModelName::Villar),
            step_rest_days: 0.1,
            t_pk_bounds: (14.0, 27.0),
            t_half_fade_bounds: (12.0, 45.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 20,
        },
        40,
        102,
    );
}

#[test]
fn regression_sn_ii_villar() {
    let pop = SupernovaIIPopulation::new(70_000.0, 0.5, -17.0, 60000.0, 60100.0);
    let insts = run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "SNII(Villar)",
            model_override: None,
            step_rest_days: 0.1,
            // SupernovaIIPopulation sets explosion-relative t0 via villar_t0_for_onset (1% onset).
            t_pk_bounds: (0.05, 85.0),
            t_half_fade_bounds: (5.0, 90.0),
            min_onset_delta_mag: Some(4.0),
            exact_peak_normalized: true,
            min_distinct_shapes: 25,
        },
        50,
        103,
    );
    // Every SN II must have positive explosion-relative t0 (no pre-exploded t0 <= 0 step-ons).
    assert!(
        insts.iter().all(|i| i.model_params["t0"] > 0.0),
        "All SupernovaIIPopulation draws must have explosion-relative t0 > 0"
    );
    // Instances with positive t0 and moderate tau_rise must rise from a fainter onset.
    let model = default_color_model(None);
    for inst in insts
        .iter()
        .filter(|i| i.model_params["t0"] > 10.0 && i.model_params["log10_tau_rise"] < 1.0)
    {
        let (rest, mags) = evaluate_multiband_grid(&model, inst, 90.0, 0.2, &["r"]);
        let met = measure_curve(&rest, &mags["r"]);
        assert!(
            met.m_onset > met.m_pk + 0.5,
            "SNII with t0={:.1} should rise after t=0 (onset={:.2}, peak={:.2})",
            inst.model_params["t0"],
            met.m_onset,
            met.m_pk
        );
    }
}

#[test]
fn regression_sn_iib_shock_cooling_bazin() {
    let pop = SupernovaIIbPopulation::new(1200.0, 0.15, -16.5, 60000.0, 60100.0);
    let insts = run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "SNIIb(Bazin)",
            model_override: None,
            step_rest_days: 0.02,
            t_pk_bounds: (0.2, 12.0),
            t_half_fade_bounds: (0.15, 5.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 25,
        },
        40,
        104,
    );
    // Verify empirical 56Ni/56Co core diffusion parameters are populated for two-component models.
    for inst in &insts {
        let m_ni = 10_f64.powf(inst.model_params["log10_mni"]);
        let tau_m = inst.model_params["tau_m"];
        let v_phot = inst.model_params["v_phot"];
        let t0_gamma = inst.model_params["t_0"];
        assert!((0.025..=0.22).contains(&m_ni), "SN IIb M_Ni out of bounds: {m_ni}");
        assert!((9.0..=22.0).contains(&tau_m), "SN IIb tau_m out of bounds: {tau_m}");
        assert!((0.55..=1.40).contains(&v_phot), "SN IIb v_phot out of bounds: {v_phot}");
        assert!((20.0..=55.0).contains(&t0_gamma), "SN IIb t_0 out of bounds: {t0_gamma}");
    }
}

#[test]
fn regression_sn_ibc_villar() {
    let pop = SupernovaIbcPopulation::new(25_000.0, 0.4, -17.5, 60000.0, 60100.0);
    run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "SNIbc(Villar)",
            model_override: None,
            step_rest_days: 0.1,
            t_pk_bounds: (10.0, 25.0),
            t_half_fade_bounds: (15.0, 60.0),
            // v19 templates store t0 ~ 9.2-10.4 d, so onset is ~1.7-4 mag below peak.
            min_onset_delta_mag: Some(1.5),
            exact_peak_normalized: true,
            // Samples randomly from 3 distinct v19 templates.
            min_distinct_shapes: 3,
        },
        40,
        105,
    );
}

#[test]
fn regression_sn_iax_villar() {
    let pop = SupernovaIaxPopulation::new(3000.0, 0.20, -15.0, 60000.0, 60100.0);
    run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "SNIax(Villar)",
            model_override: None,
            step_rest_days: 0.1,
            t_pk_bounds: (5.8, 14.2),
            t_half_fade_bounds: (8.0, 45.0),
            min_onset_delta_mag: Some(4.2),
            exact_peak_normalized: true,
            min_distinct_shapes: 25,
        },
        40,
        106,
    );
}

#[test]
fn regression_csm_interaction_villar() {
    let pop = CsmInteractionPopulation::new(250.0, 0.25, -17.5, 60000.0, 60100.0);
    run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "CSM(Villar)",
            model_override: None,
            step_rest_days: 0.05,
            t_pk_bounds: (1.9, 8.2),
            t_half_fade_bounds: (5.0, 35.0),
            min_onset_delta_mag: Some(4.2),
            exact_peak_normalized: true,
            min_distinct_shapes: 25,
        },
        40,
        107,
    );
}

#[test]
fn regression_fbot_bazin() {
    let pop = FbotPopulation::new(1000.0, 0.5, -18.7, 60000.0, 60100.0);
    run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "FBOT(Bazin)",
            model_override: None,
            step_rest_days: 0.05,
            t_pk_bounds: (0.4, 32.0),
            t_half_fade_bounds: (0.9, 15.5),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 25,
        },
        40,
        108,
    );
}

#[test]
fn regression_shocked_cocoon_bazin() {
    let pop = ShockedCocoonPopulation::new(30.0, 0.30, -16.0, 60000.0, 60100.0);
    run_parametric_class_regression(
        &pop,
        &ClassSpec {
            name: "ShockedCocoon(Bazin)",
            model_override: None,
            step_rest_days: 0.01,
            t_pk_bounds: (0.05, 8.0),
            t_half_fade_bounds: (0.04, 10.2),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 20,
        },
        40,
        109,
    );
}

#[test]
fn regression_tde_gaussian_and_luminosity_function() {
    let pop_gauss = TdePopulation::new(100.0, 0.5, -19.5, 60000.0, 60100.0);
    let tde_insts = run_parametric_class_regression(
        &pop_gauss,
        &ClassSpec {
            name: "TDE(Gaussian)",
            model_override: None,
            step_rest_days: 0.5,
            t_pk_bounds: (10.0, 290.0),
            t_half_fade_bounds: (5.0, 600.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 20,
        },
        35,
        110,
    );
    // Verify slow power-law TDE tails decay by >= 2.0 mag before hitting max_phase_days (no bright cliff).
    let tde_model = default_color_model(None);
    for (idx, inst) in tde_insts.iter().enumerate() {
        let mp = tde_model.max_phase_days_for_instance(inst);
        let (_, mags) = evaluate_multiband_grid(&tde_model, inst, mp, 1.0, &["r"]);
        let r = &mags["r"];
        let m_pk = r.iter().copied().fold(f64::INFINITY, f64::min);
        let m_end = *r.last().unwrap();
        assert!(
            m_end - m_pk >= 2.0,
            "TDE inst {idx}: truncated at max_phase={mp:.1} d while only {:.2} mag below peak",
            m_end - m_pk
        );
    }

    // Also verify Yao+2023 broken power-law LF & Karmen+2026 evolved LF populations.
    let pop_lf = TdePopulation::from_luminosity_function(0.8, 60000.0, 60100.0);
    run_parametric_class_regression(
        &pop_lf,
        &ClassSpec {
            name: "TDE(Yao23LF)",
            model_override: None,
            step_rest_days: 0.5,
            t_pk_bounds: (10.0, 290.0),
            t_half_fade_bounds: (5.0, 600.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 15,
        },
        25,
        111,
    );

    let pop_evolved = TdePopulation::from_luminosity_function_evolved(
        1.0,
        BhmfModel::Illustris,
        60000.0,
        60100.0,
    );
    let mut rng = SmallRng::seed_from_u64(112);
    let evolved_insts = pop_evolved.generate(25, &mut rng);
    assert_eq!(evolved_insts.len(), 25);
    assert!(evolved_insts
        .iter()
        .all(|i| i.peak_abs_mag >= -24.0 && i.peak_abs_mag <= -15.0));
}

#[test]
fn regression_kilonova_metzger_ensemble_and_fixed() {
    let model = ParametricModel::new();
    let max_phase = model.max_phase_days_for_type(survey_sim::types::TransientType::Kilonova);
    assert_eq!(max_phase, 25.0);

    // 1. Sampled KilonovaPopulation across g, r, i, z.
    let pop = KilonovaPopulation::new(1000.0, 0.25, -16.0, 60000.0, 60100.0);
    let mut rng = SmallRng::seed_from_u64(201);
    let instances = pop.generate(30, &mut rng);
    let mut distinct_peaks = HashSet::new();

    for (idx, inst) in instances.iter().enumerate() {
        let (rest_times, mags_by_band) =
            evaluate_multiband_grid(&model, inst, max_phase, 0.05, BANDS);

        // At t = t_exp (rest_time = 0.0), MetzgerKN returns 99.0 (no t=0 blowup).
        for &band in BANDS {
            let mags = &mags_by_band[band];
            assert_eq!(mags[0], 99.0, "KN [{band}] inst {idx}: t=0 must be 99.0 sentinel");
            assert!(
                mags.iter().all(|m| m.is_finite()),
                "KN [{band}] inst {idx}: non-finite mag"
            );
            // Active grid points (0.05 .. 15 d) must stay bright/valid without NaN or premature cliff.
            let active_slice = &mags[1..];
            let met = measure_curve(&rest_times[1..], active_slice);
            let m_pk_unext = met.m_pk
                - extinction_in_band(inst.mw_extinction_av, band)
                - host_extinction_in_band(inst.host_extinction_av, band, inst.z);
            assert!(
                m_pk_unext < 32.0 && m_pk_unext > 10.0,
                "KN [{band}] inst {idx}: unphysical unextinguished peak mag {:.2} (obs {:.2}, A_V_mw={:.2}) at z={:.3}",
                m_pk_unext,
                met.m_pk,
                inst.mw_extinction_av,
                inst.z
            );
            assert_no_nan_inf_or_bright_cliff("Kilonova", band, active_slice, met.m_pk);
        }

        let r_met = measure_curve(&rest_times[1..], &mags_by_band["r"][1..]);
        assert!(
            r_met.t_pk >= 0.05 && r_met.t_pk <= 15.0,
            "KN inst {idx}: r-band t_pk={:.2} out of bounds",
            r_met.t_pk
        );
        assert!(
            r_met.t_half_fade >= 0.1 && r_met.t_half_fade <= 20.0,
            "KN inst {idx}: r-band t_half_fade={:.2} out of bounds",
            r_met.t_half_fade
        );
        distinct_peaks.insert((
            (r_met.t_pk * 20.0).round() as i64,
            (r_met.m_pk * 20.0).round() as i64,
        ));
    }
    assert!(
        distinct_peaks.len() >= 15,
        "KilonovaPopulation shapes too degenerate: {} distinct",
        distinct_peaks.len()
    );

    // 2. FixedMetzgerKilonovaPopulation: physical parameter trends, color cooling, and (1+z) scaling.
    let cosmo = Cosmology::default();
    let fixed_blue = FixedMetzgerKilonovaPopulation::new(500.0, 0.1, 60000.0, 60010.0, 0.03, 0.25, 0.5);
    let fixed_red = FixedMetzgerKilonovaPopulation::new(500.0, 0.1, 60000.0, 60010.0, 0.03, 0.25, 10.0);

    let mut inst_blue = fixed_blue.generate(1, &mut rng).pop().unwrap();
    let mut inst_red = fixed_red.generate(1, &mut rng).pop().unwrap();
    for inst in [&mut inst_blue, &mut inst_red] {
        inst.z = 0.02;
        inst.d_l = cosmo.luminosity_distance(0.02);
        inst.mw_extinction_av = 0.0;
        inst.host_extinction_av = 0.0;
    }

    let (rest_b, mags_b) = evaluate_multiband_grid(&model, &inst_blue, max_phase, 0.05, BANDS);
    let (_, mags_r) = evaluate_multiband_grid(&model, &inst_red, max_phase, 0.05, BANDS);
    let g_pk_blue = measure_curve(&rest_b[1..], &mags_b["g"][1..]).m_pk;
    let g_pk_red = measure_curve(&rest_b[1..], &mags_r["g"][1..]).m_pk;
    assert!(
        g_pk_blue < g_pk_red,
        "Low-kappa KN should peak brighter in g-band than high-kappa KN ({g_pk_blue:.2} vs {g_pk_red:.2})"
    );

    // Blue-to-red cooling: g - i color must become redder from early (0.2 d) to later (3.0 d) phase.
    let k_early = rest_b.iter().position(|&t| (t - 0.2).abs() < 1e-6).unwrap();
    let k_late = rest_b.iter().position(|&t| (t - 3.0).abs() < 1e-6).unwrap();
    let gi_early = mags_b["g"][k_early] - mags_b["i"][k_early];
    let gi_late = mags_b["g"][k_late] - mags_b["i"][k_late];
    assert!(
        gi_late > gi_early,
        "KN blackbody should cool redward: (g-i) at 0.2d = {gi_early:.2}, at 3.0d = {gi_late:.2}"
    );

    // Cosmological dimming & (1+z) dilation for FixedMetzgerKN across z=0.02 and z=0.15.
    let mut inst_hi = inst_blue.clone();
    inst_hi.z = 0.15;
    inst_hi.d_l = cosmo.luminosity_distance(0.15);
    let (rest_hi, mags_hi) = evaluate_multiband_grid(&model, &inst_hi, max_phase, 0.05, BANDS);
    let met_lo = measure_curve(&rest_b[1..], &mags_b["r"][1..]);
    let met_hi = measure_curve(&rest_hi[1..], &mags_hi["r"][1..]);
    assert!(
        met_hi.m_pk > met_lo.m_pk + 4.0,
        "Higher-z KN must be substantially dimmer ({:.2} vs {:.2})",
        met_hi.m_pk,
        met_lo.m_pk
    );
    assert!(
        (met_hi.t_pk - met_lo.t_pk).abs() <= 0.25,
        "Rest-frame KN peak time should stay consistent under (1+z) dilation ({:.2} vs {:.2})",
        met_hi.t_pk,
        met_lo.t_pk
    );
}

#[test]
fn regression_afterglow_and_blastwave_self_contained() {
    // 1. Verify AfterglowPopulation through ParametricModel(Afterglow) across bands and z.
    let ag_pop = AfterglowPopulation::new(1.0, 2.0, -23.0, 60000.0, 60100.0);
    let ag_insts = run_parametric_class_regression(
        &ag_pop,
        &ClassSpec {
            name: "Afterglow(Parametric)",
            model_override: Some(SviModelName::Afterglow),
            step_rest_days: 0.01,
            t_pk_bounds: (0.03, 45.0),
            t_half_fade_bounds: (0.03, 50.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 20,
        },
        40,
        301,
    );
    let e_isos: HashSet<i64> = ag_insts
        .iter()
        .map(|i| (i.model_params["E_iso"].log10() * 100.0).round() as i64)
        .collect();
    assert!(e_isos.len() >= 20, "AfterglowPopulation E_iso values should be diverse");
    let mut rng = SmallRng::seed_from_u64(302);

    // 2. Self-contained BlastwaveModel regression with inline GrbCatalog (no external HDF5/grid).
    let csv_data = "\
z,d_L,Eiso,Gamma_0,thv,logn0,logepse,logepsB,logthc,p,av,p_rvs,logepse_rvs,logepsB_rvs,detectable,peak_mag,Swift_flux,Fermi_flux
0.2,3.09e27,1e52,100.0,0.02,-1.0,-1.0,-2.0,-1.0,2.3,0.0,2.3,-1.0,-2.0,True,18.0,1e-7,1e-7
0.3,4.85e27,1e52,100.0,0.03,-1.0,-1.0,-2.0,-1.0,2.3,0.0,2.3,-1.0,-2.0,True,19.0,1e-7,1e-7
";
    let temp_csv = std::env::temp_dir().join(format!(
        "survey_sim_grb_regression_{}.csv",
        std::process::id()
    ));
    std::fs::write(&temp_csv, csv_data).expect("write inline GRB catalog");
    let catalog = Arc::new(
        GrbCatalog::from_csv(temp_csv.to_str().unwrap()).expect("load inline GRB catalog"),
    );
    let _ = std::fs::remove_file(&temp_csv);

    let mut band_freqs = HashMap::new();
    band_freqs.insert("g".to_string(), 6.29e14);
    band_freqs.insert("r".to_string(), 4.81e14);
    band_freqs.insert("i".to_string(), 3.93e14);
    band_freqs.insert("z".to_string(), 3.45e14);
    let bw = BlastwaveModel::new("sync_ssa_smooth", band_freqs).with_max_phase(30.0);

    // Evaluate OnAxisGrbPopulation and verify OffAxisGrbPopulation + GrbPopulation generation.
    let on_axis = OnAxisGrbPopulation::new(Arc::clone(&catalog), 1.3, 2.0, 60000.0, 60010.0);
    let off_axis = OffAxisGrbPopulation::new(Arc::clone(&catalog), 800.0, 0.3, 60000.0, 60010.0);
    let grb_pop = GrbPopulation::new(catalog, 1.0, 2.0, 60000.0, 60010.0);

    let mut on_inst = on_axis.generate(1, &mut rng).pop().unwrap();
    on_inst.mw_extinction_av = 0.0;
    on_inst.host_extinction_av = 0.0;

    let off_insts = off_axis.generate(5, &mut rng);
    assert!(off_insts.iter().all(|i| i.model_params["theta_v"] > 10_f64.powf(i.model_params["logthc"])));
    let _grb_insts = grb_pop.generate(5, &mut rng);

    // Direct EATS evaluation across g, r, i, z (4 times * 4 bands = 16 <= MAX_EATS_CALLS=30).
    let rest_days = [0.05, 0.3, 2.0, 10.0];
    let mut times_mjd = Vec::new();
    let mut bands = Vec::new();
    for &t_r in &rest_days {
        let t_mjd = on_inst.t_exp + t_r * (1.0 + on_inst.z);
        for &b in BANDS {
            times_mjd.push(t_mjd);
            bands.push(Band::new(b));
        }
    }

    let eval_on = bw.evaluate(&on_inst, &times_mjd, &bands).expect("blastwave on-axis");
    assert_eq!(eval_on.times_mjd.len(), times_mjd.len());
    for (b_idx, &b) in BANDS.iter().enumerate() {
        let mags = &eval_on.apparent_mags[b];
        assert_eq!(
            mags.len(),
            times_mjd.len(),
            "Blastwave [{b}] must stay global-index aligned with times_mjd"
        );
        assert!(mags.iter().all(|m| m.is_finite()), "Blastwave [{b}]: non-finite mag");
        for k in 0..rest_days.len() {
            for other_b_idx in 0..BANDS.len() {
                let global_idx = k * BANDS.len() + other_b_idx;
                if other_b_idx == b_idx {
                    assert!(
                        mags[global_idx] < 35.0,
                        "Blastwave [{b}] at global idx {global_idx}: unexpected faint/99 mag {:.3}",
                        mags[global_idx]
                    );
                } else {
                    assert_eq!(
                        mags[global_idx], 99.0,
                        "Blastwave [{b}] off-band slot {global_idx} must be 99.0 sentinel"
                    );
                }
            }
        }
    }
    // Synchrotron spectrum is red (F_nu decreases with nu): m_z <= m_i <= m_r <= m_g.
    for k in 0..rest_days.len() {
        let base = k * BANDS.len();
        let mg = eval_on.apparent_mags["g"][base];
        let mr = eval_on.apparent_mags["r"][base + 1];
        let mi = eval_on.apparent_mags["i"][base + 2];
        let mz = eval_on.apparent_mags["z"][base + 3];
        assert!(
            mz <= mi + 1e-6 && mi <= mr + 1e-6 && mr <= mg + 1e-6,
            "Synchrotron color ordering violated at epoch {k}: g={mg:.3}, r={mr:.3}, i={mi:.3}, z={mz:.3}"
        );
    }

    // Cosmological dimming & (1+z) dilation check on BlastwaveModel at z=0.2 vs z=0.8.
    let cosmo = Cosmology::default();
    let mut on_hi = on_inst.clone();
    on_hi.z = 0.8;
    on_hi.d_l = cosmo.luminosity_distance(0.8);
    let r_times_hi: Vec<f64> = rest_days
        .iter()
        .map(|&t_r| on_hi.t_exp + t_r * (1.0 + on_hi.z))
        .collect();
    let r_bands_hi = vec![Band::new("r"); rest_days.len()];
    let eval_hi = bw.evaluate(&on_hi, &r_times_hi, &r_bands_hi).expect("blastwave z=0.8");
    for (k, &m_hi) in eval_hi.apparent_mags["r"].iter().enumerate() {
        let m_lo = eval_on.apparent_mags["r"][k * BANDS.len() + 1];
        assert!(m_hi.is_finite() && m_hi < 35.0);
        assert!(
            m_hi > m_lo + 1.5,
            "Blastwave z=0.8 must be dimmer than z=0.2 at epoch {k}: {m_hi:.2} vs {m_lo:.2}"
        );
    }

    // Pre-explosion and post-max_phase sentinel check on BlastwaveModel.
    let sent_eval = bw
        .evaluate(
            &on_inst,
            &[on_inst.t_exp - 1.0, on_inst.t_exp + 40.0 * (1.0 + on_inst.z)],
            &[Band::new("r"), Band::new("r")],
        )
        .expect("blastwave sentinel");
    assert_eq!(sent_eval.apparent_mags["r"], vec![99.0, 99.0]);
}

#[derive(Clone, Copy)]
enum SyntheticParametricKind {
    Arnett,
    Magnetar,
    ShockCooling,
}

struct SyntheticParametricPopulation {
    kind: SyntheticParametricKind,
    transient_type: TransientType,
    peak_abs_mag: f64,
}

impl PopulationGenerator for SyntheticParametricPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        use rand::Rng;
        let cosmo = Cosmology::default();
        (0..n)
            .map(|_| {
                let z = rng.random_range(0.02..0.45);
                let mut params = HashMap::new();
                match self.kind {
                    SyntheticParametricKind::Arnett => {
                        params.insert("tau_m".into(), rng.random_range(6.0..28.0));
                        params.insert("f_ni".into(), rng.random_range(0.55..0.95));
                    }
                    SyntheticParametricKind::Magnetar => {
                        params.insert("tau_sd".into(), rng.random_range(3.0..25.0));
                        params.insert("tau_diff".into(), rng.random_range(3.0..15.0));
                    }
                    SyntheticParametricKind::ShockCooling => {
                        params.insert("n".into(), rng.random_range(0.3..0.8));
                        params.insert("tau_tr".into(), rng.random_range(2.0..12.0));
                    }
                }
                TransientInstance {
                    coord: SkyCoord::new(rng.random_range(0.0..360.0), rng.random_range(-70.0..70.0)),
                    z,
                    d_l: cosmo.luminosity_distance(z),
                    t_exp: 60000.0 + rng.random_range(0.0..50.0),
                    peak_abs_mag: self.peak_abs_mag + rng.random_range(-0.6..0.6),
                    transient_type: self.transient_type,
                    model_params: params,
                    mw_extinction_av: rng.random_range(0.0..0.15),
                    host_extinction_av: rng.random_range(0.0..0.25),
                }
            })
            .collect()
    }

    fn volumetric_rate(&self) -> f64 {
        100.0
    }

    fn transient_type(&self) -> TransientType {
        self.transient_type
    }
}

#[test]
fn regression_arnett_magnetar_shockcooling_parametric() {
    let arnett_pop = SyntheticParametricPopulation {
        kind: SyntheticParametricKind::Arnett,
        transient_type: TransientType::SupernovaIa,
        peak_abs_mag: -19.0,
    };
    run_parametric_class_regression(
        &arnett_pop,
        &ClassSpec {
            name: "Arnett(Parametric)",
            model_override: Some(SviModelName::Arnett),
            step_rest_days: 0.1,
            t_pk_bounds: (8.0, 50.0),
            t_half_fade_bounds: (10.0, 88.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 20,
        },
        30,
        401,
    );

    let magnetar_pop = SyntheticParametricPopulation {
        kind: SyntheticParametricKind::Magnetar,
        transient_type: TransientType::Custom,
        peak_abs_mag: -20.5,
    };
    run_parametric_class_regression(
        &magnetar_pop,
        &ClassSpec {
            name: "Magnetar(Parametric)",
            model_override: Some(SviModelName::Magnetar),
            step_rest_days: 0.1,
            t_pk_bounds: (2.0, 30.0),
            t_half_fade_bounds: (2.0, 55.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 20,
        },
        30,
        402,
    );

    let sc_pop = SyntheticParametricPopulation {
        kind: SyntheticParametricKind::ShockCooling,
        transient_type: TransientType::SupernovaIIb,
        peak_abs_mag: -17.0,
    };
    run_parametric_class_regression(
        &sc_pop,
        &ClassSpec {
            name: "ShockCooling(Parametric)",
            model_override: Some(SviModelName::ShockCooling),
            step_rest_days: 0.05,
            t_pk_bounds: (0.4, 6.0),
            t_half_fade_bounds: (0.4, 15.0),
            min_onset_delta_mag: Some(4.8),
            exact_peak_normalized: true,
            min_distinct_shapes: 20,
        },
        30,
        403,
    );
}
