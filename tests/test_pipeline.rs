use std::collections::HashMap;

use survey_sim::detection::DetectionCriteria;
use survey_sim::lightcurve::parametric::ParametricModel;
use survey_sim::pipeline::SimulationPipeline;
use survey_sim::population::generator::KilonovaPopulation;
use survey_sim::survey::{SurveyObservation, SurveyStore};
use survey_sim::types::{Band, SkyCoord};

/// Create a small synthetic survey for testing.
fn make_synthetic_survey() -> SurveyStore {
    let mut observations = Vec::new();
    let mut obs_id = 0u64;

    // Create observations covering a grid of the sky over 1 year.
    for night in 0..365 {
        let mjd = 60000.0 + night as f64;
        for ra_block in 0..12 {
            let ra = ra_block as f64 * 30.0;
            for dec_block in 0..6 {
                let dec = -60.0 + dec_block as f64 * 20.0;
                for band in &["g", "r", "i"] {
                    observations.push(SurveyObservation {
                        obs_id,
                        coord: SkyCoord::new(ra, dec),
                        mjd,
                        band: Band::new(band),
                        five_sigma_depth: 24.0,
                        seeing_fwhm: 1.0,
                        exposure_time: 30.0,
                        airmass: 1.2,
                        sky_brightness: 21.0,
                        night: night as i64,
                    });
                    obs_id += 1;
                }
            }
        }
    }

    SurveyStore::new(observations, 4)
}

#[test]
fn test_pipeline_smoke() {
    let survey = make_synthetic_survey();
    println!(
        "Synthetic survey: {} obs, {:.1} years",
        survey.len(),
        survey.duration_years
    );

    let mut pipeline = SimulationPipeline::new(
        survey,
        DetectionCriteria {
            min_detections: 2,
            min_bands: 1,
            min_per_band: 1,
            max_timespan_days: 30.0,
            snr_threshold: 5.0,
            ..Default::default()
        },
        1000, // small for smoke test
        42,
    );

    let kn_pop = KilonovaPopulation::new(1000.0, 0.1, -16.0, 60000.0, 60365.0);
    pipeline.add_population(Box::new(kn_pop));
    pipeline.add_model("Kilonova", Box::new(ParametricModel::new().with_model(
        lightcurve_fitting::SviModelName::MetzgerKN,
    )));

    let result = pipeline.run();
    println!("{}", result);

    assert_eq!(result.n_simulated, 1000);
    // At least some should be detected with our very dense survey.
    println!(
        "Detected: {} / {} ({:.1}%)",
        result.n_detected,
        result.n_simulated,
        100.0 * result.n_detected as f64 / result.n_simulated as f64
    );
    // With z_max=0.1 and depth=24, we expect a reasonable detection rate.
    assert!(result.n_detected > 0, "Expected at least some detections");
}

struct CatalogEvolvedTestPop {
    evol_factor: f64,
    inner: KilonovaPopulation,
}

impl survey_sim::population::PopulationGenerator for CatalogEvolvedTestPop {
    fn generate(
        &self,
        n: usize,
        rng: &mut dyn rand::RngCore,
    ) -> Vec<survey_sim::types::TransientInstance> {
        self.inner.generate(n, rng)
    }

    fn volumetric_rate(&self) -> f64 {
        self.inner.volumetric_rate()
    }

    fn transient_type(&self) -> survey_sim::types::TransientType {
        self.inner.transient_type()
    }

    fn z_max(&self) -> f64 {
        self.inner.z_max()
    }

    fn rate_evolution(&self, _z: f64) -> f64 {
        self.evol_factor
    }

    fn unbinned_vt_weight(&self, _z: f64, _cosmo: &survey_sim::types::Cosmology) -> Option<f64> {
        None
    }
}

#[test]
fn test_labeled_catalog_fallback_preserves_rate_evolution_and_padding() {
    // Exercises the binned `compute_rate_with_evolution` fallback (`unbinned_vt_weight == None`)
    // when wrapped in `add_labeled_population` and combined with `pre_survey_padding_days`.
    let mut obs = Vec::new();
    for day in 0..=10 {
        obs.push(SurveyObservation {
            obs_id: day as u64,
            coord: SkyCoord::new(180.0, 0.0),
            mjd: 60000.0 + day as f64,
            band: Band::new("r"),
            five_sigma_depth: 26.0,
            seeing_fwhm: 1.0,
            exposure_time: 30.0,
            airmass: 1.1,
            sky_brightness: 21.0,
            night: day,
        });
    }
    let criteria = DetectionCriteria {
        min_detections: 2,
        min_bands: 1,
        min_per_band: 1,
        max_timespan_days: 30.0,
        snr_threshold: 5.0,
        noiseless: true,
        ..Default::default()
    };

    let run_case = |evol_factor: f64, pad_days: f64| -> survey_sim::efficiency::rates::RateSummary {
        let store = SurveyStore::new(obs.clone(), 4).with_fov_radius(180.0);
        let mut pipe = SimulationPipeline::new(store, criteria.clone(), 400, 99)
            .with_pre_survey_padding_days(pad_days);
        let pop = CatalogEvolvedTestPop {
            evol_factor,
            inner: KilonovaPopulation::new(100.0, 0.05, -18.0, 60000.0, 60010.0),
        };
        pipe.add_labeled_population("CatKN", Box::new(pop));
        pipe.add_model(
            "CatKN",
            Box::new(ParametricModel::new().with_model(lightcurve_fitting::SviModelName::MetzgerKN)),
        );
        let res = pipe.run();
        assert!(res.efficiency_grids.contains_key("CatKN"));
        res.rate_summaries[0].clone()
    };

    let rs_flat = run_case(1.0, 0.0);
    let rs_evol = run_case(3.0, 0.0);
    assert!(rs_flat.detections_total > 0.0);
    // Identical seed + instances -> 3x rate_evolution scales binned <VT> and detections by exact 3.0x
    assert!((rs_evol.detections_total / rs_flat.detections_total - 3.0).abs() < 1e-10);
    assert!((rs_evol.detections_per_year / rs_flat.detections_per_year - 3.0).abs() < 1e-10);
    let rec = rs_evol.recovery.expect("expected rate recovery");
    assert!((rec.recovered_rate - 100.0).abs() < 1e-9);

    // Non-zero pre-survey padding increases injection_duration_years from 10d to 15d
    let rs_padded = run_case(3.0, 5.0);
    assert!(rs_padded.detections_total > rs_evol.detections_total);
}

#[test]
fn test_unique_label_collision_avoidance_and_empty_or_nonfinite_padding_safety() {
    let obs = vec![
        SurveyObservation {
            obs_id: 0,
            coord: SkyCoord::new(180.0, 0.0),
            mjd: 60000.0,
            band: Band::new("r"),
            five_sigma_depth: 25.0,
            seeing_fwhm: 1.0,
            exposure_time: 30.0,
            airmass: 1.1,
            sky_brightness: 21.0,
            night: 0,
        },
        SurveyObservation {
            obs_id: 1,
            coord: SkyCoord::new(180.0, 0.0),
            mjd: 60001.0,
            band: Band::new("r"),
            five_sigma_depth: 25.0,
            seeing_fwhm: 1.0,
            exposure_time: 30.0,
            airmass: 1.1,
            sky_brightness: 21.0,
            night: 1,
        },
    ];
    let criteria = DetectionCriteria {
        min_detections: 1,
        min_bands: 1,
        min_per_band: 1,
        noiseless: true,
        ..Default::default()
    };

    let store = SurveyStore::new(obs, 4).with_fov_radius(180.0);
    let mut pipe = SimulationPipeline::new(store, criteria.clone(), 20, 42)
        .with_pre_survey_padding_days(f64::INFINITY);
    pipe.add_population(Box::new(KilonovaPopulation::new(50.0, 0.05, -18.0, 60000.0, 60001.0)));
    pipe.add_labeled_population(
        "Kilonova_2",
        Box::new(KilonovaPopulation::new(25.0, 0.05, -18.0, 60000.0, 60001.0)),
    );
    pipe.add_population(Box::new(KilonovaPopulation::new(10.0, 0.05, -18.0, 60000.0, 60001.0)));
    pipe.add_model(
        "Kilonova",
        Box::new(ParametricModel::new().with_model(lightcurve_fitting::SviModelName::MetzgerKN)),
    );
    pipe.add_model(
        "Kilonova_2",
        Box::new(ParametricModel::new().with_model(lightcurve_fitting::SviModelName::MetzgerKN)),
    );

    let res = pipe.run();
    let labels: Vec<&str> = res.rate_summaries.iter().map(|r| r.transient_type.as_str()).collect();
    assert_eq!(labels, vec!["Kilonova", "Kilonova_2", "Kilonova_3"]);
    assert_eq!(res.efficiency_grids.len(), 3);
    assert!(res.rate_summaries.iter().all(|r| r.detections_total.is_finite() && r.detections_per_year.is_finite()));

    // Empty SurveyStore + positive padding must remain finite (0.0 rates, no NaN).
    let empty_store = SurveyStore::new(Vec::new(), 4);
    let mut empty_pipe =
        SimulationPipeline::new(empty_store, criteria, 10, 42).with_pre_survey_padding_days(5.0);
    empty_pipe.add_population(Box::new(KilonovaPopulation::new(50.0, 0.05, -18.0, 60000.0, 60001.0)));
    empty_pipe.add_model(
        "Kilonova",
        Box::new(ParametricModel::new().with_model(lightcurve_fitting::SviModelName::MetzgerKN)),
    );
    let empty_res = empty_pipe.run();
    assert_eq!(empty_res.rate_summaries[0].detections_total, 0.0);
    assert_eq!(empty_res.rate_summaries[0].detections_per_year, 0.0);
}
