pub mod too;

use std::collections::HashMap;

use rayon::prelude::*;

use crate::detection::{
    apply_post_detection_cuts, evaluate_detection_pipeline, instance_noise_seed,
    is_detectable_for_noise_seed, is_potentially_detectable_with_model, DetectionCriteria,
    DetectionResult,
};
use crate::efficiency::rates::{
    compute_rate_with_evolution, estimate_survey_omega, recover_rate_from_vt, RateSummary,
};
use crate::efficiency::{EfficiencyGrid, GridAxis};
use crate::lightcurve::{LightcurveEvaluation, LightcurveModel};
use crate::population::{PopulationGenerator, TransientPopulation};
use crate::skymap::Skymap;
use crate::survey::{SurveyObservation, SurveyStore};
use crate::types::{Band, Cosmology, TransientInstance};

/// End-to-end simulation pipeline.
pub struct SimulationPipeline {
    /// The loaded survey schedule.
    pub survey: SurveyStore,
    /// Transient populations to simulate.
    pub populations: Vec<Box<dyn PopulationGenerator>>,
    /// Lightcurve models keyed by population label or transient type name.
    pub models: HashMap<String, Box<dyn LightcurveModel>>,
    /// Detection criteria.
    pub criteria: DetectionCriteria,
    /// Number of transients to simulate per population.
    pub n_transients: usize,
    /// Random seed.
    pub seed: u64,
    /// Cosmology.
    pub cosmology: Cosmology,
    /// Number of redshift bins for the efficiency grid.
    pub n_z_bins: usize,
    /// Optional 2D/3D gravitational-wave skymap localization overriding isotropic sky/distance draws.
    pub skymap: Option<Skymap>,
    /// Optional fixed trigger/explosion MJD overriding uniform explosion-time draws.
    pub trigger_mjd: Option<f64>,
    /// Optional pre-survey explosion-time boundary padding in days (`t_exp` drawn over
    /// `[survey.mjd_min - pad, survey.mjd_max]`, scaling `<VT>` by `T_inj / T_survey`).
    pub pre_survey_padding_days: f64,
}

/// Result of a simulation run.
pub struct SimulationResult {
    /// Rate summaries per population.
    pub rate_summaries: Vec<RateSummary>,
    /// Primary/last efficiency grid (kept for backwards compatibility).
    pub efficiency_grid: EfficiencyGrid,
    /// Per-population efficiency grids keyed by resolved population label.
    pub efficiency_grids: HashMap<String, EfficiencyGrid>,
    /// Detection results for all evaluated (post-prefilter) transients, always including every detected transient.
    pub detection_results: Vec<(TransientInstance, DetectionResult)>,
    /// Total transients simulated.
    pub n_simulated: usize,
    /// Total transients detected.
    pub n_detected: usize,
}

impl std::fmt::Display for SimulationResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "=== Simulation Result ===")?;
        writeln!(f, "Simulated: {}", self.n_simulated)?;
        writeln!(
            f,
            "Detected: {} ({:.2}%)",
            self.n_detected,
            100.0 * self.n_detected as f64 / self.n_simulated.max(1) as f64
        )?;
        writeln!(f)?;
        for rs in &self.rate_summaries {
            write!(f, "{}", rs)?;
        }
        Ok(())
    }
}

impl SimulationPipeline {
    /// Create a 3-phase Monte Carlo simulation pipeline for `n_transients` per population using `seed`.
    pub fn new(
        survey: SurveyStore,
        criteria: DetectionCriteria,
        n_transients: usize,
        seed: u64,
    ) -> Self {
        Self {
            survey,
            populations: Vec::new(),
            models: HashMap::new(),
            criteria,
            n_transients,
            seed,
            cosmology: Cosmology::default(),
            n_z_bins: 30,
            skymap: None,
            trigger_mjd: None,
            pre_survey_padding_days: 0.0,
        }
    }

    /// Attach a 2D/3D HEALPix gravitational-wave localization skymap to override sky/distance draws.
    pub fn with_skymap(mut self, skymap: Skymap) -> Self {
        self.skymap = Some(skymap);
        self
    }

    /// Fix the explosion/trigger epoch for all simulated transients to `trigger_mjd` (MJD).
    pub fn with_trigger_mjd(mut self, trigger_mjd: f64) -> Self {
        self.trigger_mjd = Some(trigger_mjd);
        self
    }

    /// Extend explosion times to `[survey.mjd_min - padding_days, survey.mjd_max]` (non-negative days).
    pub fn with_pre_survey_padding_days(mut self, padding_days: f64) -> Self {
        self.pre_survey_padding_days = padding_days.max(0.0);
        self
    }

    /// Append a transient population generator keyed by its default `TransientType` name.
    pub fn add_population(&mut self, pop: Box<dyn PopulationGenerator>) {
        self.populations.push(pop);
    }

    /// Append a population generator under a custom `label` (matched against `models` keys).
    pub fn add_labeled_population(&mut self, label: &str, pop: Box<dyn PopulationGenerator>) {
        self.populations
            .push(Box::new(TransientPopulation::new(label, pop)));
    }

    /// Register a light-curve model under `name` (matching a population label or `TransientType` name).
    pub fn add_model(&mut self, name: &str, model: Box<dyn LightcurveModel>) {
        self.models.insert(name.to_string(), model);
    }

    /// Run the full simulation pipeline.
    ///
    /// Three-phase execution:
    /// 1. Spatial-temporal matching (parallel)
    /// 2. Lightcurve evaluation (sequential for Python models, parallel otherwise)
    /// 3. Detection evaluation (parallel)
    pub fn run(&self) -> SimulationResult {
        use rand::SeedableRng;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(self.seed);

        let mut all_instances = Vec::new();
        let mut all_detection_results = Vec::new();
        let mut rate_summaries = Vec::new();

        // Determine z_max from populations for efficiency grid.
        let _z_max = self
            .populations
            .iter()
            .map(|_p| {
                // We need to get z_max from somewhere. For now, use the max z
                // from generated instances.
                0.5 // default; will be updated after generation
            })
            .fold(0.0f64, f64::max);

        // Build default efficiency grid and per-population efficiency grids map.
        let mut last_grid =
            EfficiencyGrid::new(vec![GridAxis::uniform("z", 0.0, 1.0, self.n_z_bins)]);
        let mut efficiency_grids: HashMap<String, EfficiencyGrid> = HashMap::new();
        let mut label_counts: HashMap<String, usize> = HashMap::new();
        let pad_days = self.pre_survey_padding_days.max(0.0);
        let injection_duration_years = if self.survey.duration_years > 0.0 || pad_days > 0.0 {
            ((self.survey.mjd_max - (self.survey.mjd_min - pad_days)) / 365.25).max(0.0)
        } else {
            0.0
        };

        for (pop_idx, pop) in self.populations.iter().enumerate() {
            let type_name = pop.transient_type().to_string();
            let base_label = pop
                .population_label()
                .map(|s| s.to_string())
                .unwrap_or_else(|| type_name.clone());
            let count = label_counts.entry(base_label.clone()).or_insert(0);
            *count += 1;
            let pop_label = if *count == 1 {
                base_label.clone()
            } else {
                format!("{}_{}", base_label, *count)
            };

            log::info!(
                "Generating {} {} transients (label='{}')...",
                self.n_transients,
                type_name,
                pop_label
            );

            // Phase 0: Generate population.
            let mut instances = pop.generate(self.n_transients, &mut rng);
            if pad_days > 0.0
                && self.trigger_mjd.is_none()
                && self.survey.mjd_max.is_finite()
                && self.survey.mjd_min.is_finite()
            {
                use rand::Rng;
                let t_lo = self.survey.mjd_min - pad_days;
                let t_hi = self.survey.mjd_max;
                if t_hi > t_lo {
                    for inst in instances.iter_mut() {
                        inst.t_exp = t_lo + rng.random::<f64>() * (t_hi - t_lo);
                    }
                }
            }
            if let Some(ref map) = self.skymap {
                map.place_instances(&mut instances, &self.cosmology, &mut rng);
            }
            if let Some(t_exp) = self.trigger_mjd {
                for inst in instances.iter_mut() {
                    inst.t_exp = t_exp;
                }
            }

            let pop_z_max = pop
                .z_max()
                .max(instances.iter().map(|i| i.z).fold(0.0_f64, f64::max));

            let mut grid = EfficiencyGrid::new(vec![GridAxis::uniform(
                "z",
                0.0,
                (pop_z_max * 1.05).max(1e-6),
                self.n_z_bins,
            )]);

            // Determine which model to use: prefer exact population label, fall back to transient type name.
            let model = self
                .models
                .get(&pop_label)
                .or_else(|| self.models.get(&base_label))
                .or_else(|| self.models.get(&type_name));

            if model.is_none() {
                log::warn!(
                    "No model configured for label '{}' (type '{}'), skipping.",
                    pop_label,
                    type_name
                );
                continue;
            }
            let model = model.unwrap();

            let uses_python = model.requires_gil();

            // Phase 1: Spatial-temporal matching (parallel).
            log::info!("Phase 1: Spatial-temporal matching...");

            let matched: Vec<(usize, Vec<usize>)> = instances
                .par_iter()
                .enumerate()
                .filter_map(|(i, inst)| {
                    if self.criteria.min_galactic_lat > 0.0
                        && inst.coord.galactic_lat().abs() < self.criteria.min_galactic_lat
                    {
                        return None;
                    }
                    let time_window = model.max_phase_days_for_instance(inst);
                    let mjd_min = inst.t_exp;
                    let mjd_max = inst.t_exp + time_window * (1.0 + inst.z);
                    let obs_indices = self.survey.query(&inst.coord, mjd_min, mjd_max);
                    if obs_indices.is_empty() {
                        None
                    } else {
                        Some((i, obs_indices))
                    }
                })
                .collect();

            log::info!(
                "  {} / {} transients have overlapping observations",
                matched.len(),
                instances.len()
            );

            // Phase 2 & 3: Lightcurve and detection evaluation.
            log::info!("Phase 2 & 3: Lightcurve evaluation & detection...");
            let criteria = &self.criteria;
            let pipeline_seed = self.seed;
            let detection_results: Vec<(usize, DetectionResult)> = if uses_python {
                // Sequential for Python models (GIL constraint).
                let evaluations: Vec<(usize, Vec<usize>, LightcurveEvaluation)> = matched
                    .iter()
                    .filter(|(inst_idx, obs_indices)| {
                        let inst = &instances[*inst_idx];
                        if !is_potentially_detectable_with_model(
                            inst,
                            obs_indices,
                            &self.survey,
                            criteria,
                            Some(model.as_ref()),
                        ) {
                            return false;
                        }
                        if let Some(lb) = model.strict_abs_mag_lower_bound(inst) {
                            let sample_seed = instance_noise_seed(pipeline_seed, pop_idx, *inst_idx);
                            return is_detectable_for_noise_seed(
                                inst,
                                obs_indices,
                                &self.survey,
                                criteria,
                                lb,
                                sample_seed,
                            );
                        }
                        true
                    })
                    .filter_map(|(inst_idx, obs_indices)| {
                        let inst = &instances[*inst_idx];
                        let times: Vec<f64> = obs_indices
                            .iter()
                            .map(|&oi| self.survey.get(oi).mjd)
                            .collect();
                        let bands: Vec<_> = obs_indices
                            .iter()
                            .map(|&oi| self.survey.get(oi).band.clone())
                            .collect();

                        match model.evaluate(inst, &times, &bands) {
                            Ok(eval) => Some((*inst_idx, obs_indices.clone(), eval)),
                            Err(e) => {
                                log::debug!("Lightcurve eval failed for instance {}: {}", inst_idx, e);
                                None
                            }
                        }
                    })
                    .collect();

                evaluations
                    .into_iter()
                    .map(|(inst_idx, obs_indices, eval)| {
                        let inst = &instances[inst_idx];
                        let obs_refs: Vec<&SurveyObservation> = obs_indices
                            .iter()
                            .map(|&oi| self.survey.get(oi))
                            .collect();
                        let depths: Vec<f64> = obs_indices
                            .iter()
                            .map(|&oi| self.survey.depth_at(oi, &inst.coord))
                            .collect();
                        let sample_seed = instance_noise_seed(pipeline_seed, pop_idx, inst_idx);
                        let (mut result, _, _) = evaluate_detection_pipeline(
                            &eval,
                            &obs_refs,
                            Some(&depths),
                            criteria,
                            Some(inst.t_exp),
                            Some(sample_seed),
                            false,
                            false,
                        );
                        apply_post_detection_cuts(&mut result, &inst.coord, criteria, sample_seed);
                        (inst_idx, result)
                    })
                    .collect()
            } else {
                // Fused parallel path for Rust-native models:
                matched
                    .par_iter()
                    .filter(|(inst_idx, obs_indices)| {
                        let inst = &instances[*inst_idx];
                        if !is_potentially_detectable_with_model(
                            inst,
                            obs_indices,
                            &self.survey,
                            criteria,
                            Some(model.as_ref()),
                        ) {
                            return false;
                        }
                        if let Some(lb) = model.strict_abs_mag_lower_bound(inst) {
                            let sample_seed = instance_noise_seed(pipeline_seed, pop_idx, *inst_idx);
                            return is_detectable_for_noise_seed(
                                inst,
                                obs_indices,
                                &self.survey,
                                criteria,
                                lb,
                                sample_seed,
                            );
                        }
                        true
                    })
                    .filter_map(|(inst_idx, obs_indices)| {
                        let inst = &instances[*inst_idx];
                        let obs_refs: Vec<&SurveyObservation> = obs_indices
                            .iter()
                            .map(|&oi| self.survey.get(oi))
                            .collect();
                        let depths: Vec<f64> = obs_indices
                            .iter()
                            .map(|&oi| self.survey.depth_at(oi, &inst.coord))
                            .collect();
                        let times: Vec<f64> = obs_refs.iter().map(|o| o.mjd).collect();
                        let bands: Vec<Band> = obs_refs.iter().map(|o| o.band.clone()).collect();

                        match model.evaluate(inst, &times, &bands) {
                            Ok(eval) => {
                                let sample_seed =
                                    instance_noise_seed(pipeline_seed, pop_idx, *inst_idx);
                                let (mut result, _, _) =
                                    evaluate_detection_pipeline(
                                        &eval,
                                        &obs_refs,
                                        Some(&depths),
                                        criteria,
                                        Some(inst.t_exp),
                                        Some(sample_seed),
                                        false,
                                        false,
                                    );
                                apply_post_detection_cuts(
                                    &mut result,
                                    &inst.coord,
                                    criteria,
                                    sample_seed,
                                );
                                Some((*inst_idx, result))
                            }
                            Err(e) => {
                                log::debug!("Lightcurve eval failed for instance {}: {}", inst_idx, e);
                                None
                            }
                        }
                    })
                    .collect()
            };

            // Accumulate into efficiency grid without per-instance HashMap allocations.
            let mut n_detected = 0usize;
            let mut det_flags = vec![false; instances.len()];
            for (inst_idx, det) in &detection_results {
                if det.detected {
                    det_flags[*inst_idx] = true;
                    n_detected += 1;
                }
            }
            for (i, inst) in instances.iter().enumerate() {
                grid.record_1d(inst.z, det_flags[i]);
            }

            // Compute rate & effective <VT> via exact unbinned Horvitz-Thompson Monte Carlo
            // estimator (Horvitz & Thompson 1952; Tiwari 2018) whenever the population exposes
            // an exact sampling volume weight V(pop.z_max()) / (1 + z_i), falling back to the
            // binned EfficiencyGrid integral only for empirical catalog-sampled populations.
            let eff_vs_z = grid.marginalize_over("z").unwrap_or_default();
            let survey_omega = estimate_survey_omega(
                self.survey.n_pixels(),
                self.survey.nside(),
            );
            let omega_full_sky = 4.0 * std::f64::consts::PI;

            let overall_eff = if self.n_transients > 0 {
                n_detected as f64 / self.n_transients as f64
            } else {
                0.0
            };

            let unbinned_vt_opt: Option<f64> = if self.skymap.is_some() {
                Some(0.0)
            } else if self.n_transients > 0
                && pop.unbinned_vt_weight(0.0, &self.cosmology).is_some()
            {
                let sum_v_weights: f64 = detection_results
                    .iter()
                    .filter(|(_, det)| det.detected)
                    .filter_map(|(idx, _)| {
                        pop.unbinned_vt_weight(instances[*idx].z, &self.cosmology)
                    })
                    .sum();
                Some(injection_duration_years * sum_v_weights / self.n_transients as f64)
            } else {
                None
            };

            let (rate_per_year, detections_total, recovery) = if self.skymap.is_some() {
                (0.0, 0.0, None)
            } else if let Some(effective_vt) = unbinned_vt_opt {
                let det_total = pop.volumetric_rate() * effective_vt;
                let det_yr = if self.survey.duration_years > 0.0 {
                    det_total / self.survey.duration_years
                } else {
                    0.0
                };
                let rec =
                    Some(recover_rate_from_vt(effective_vt, det_total, pop.volumetric_rate()));
                (det_yr, det_total, rec)
            } else {
                let unit_rate = compute_rate_with_evolution(
                    &eff_vs_z,
                    1.0,
                    omega_full_sky,
                    &self.cosmology,
                    |z| pop.rate_evolution(z),
                );
                let effective_vt = unit_rate * injection_duration_years;
                let det_total = pop.volumetric_rate() * effective_vt;
                let det_yr = if self.survey.duration_years > 0.0 {
                    det_total / self.survey.duration_years
                } else {
                    0.0
                };
                let rec =
                    Some(recover_rate_from_vt(effective_vt, det_total, pop.volumetric_rate()));
                (det_yr, det_total, rec)
            };

            rate_summaries.push(RateSummary {
                transient_type: pop_label.clone(),
                volumetric_rate: pop.volumetric_rate(),
                detections_per_year: rate_per_year,
                detections_total,
                overall_efficiency: overall_eff,
                survey_omega_sr: survey_omega,
                z_max: pop_z_max,
                recovery,
            });

            last_grid = grid.clone();
            efficiency_grids.insert(pop_label, grid);

            // Collect results.
            for (inst_idx, det) in detection_results {
                all_detection_results.push((instances[inst_idx].clone(), det));
            }
            all_instances.extend(instances);
        }

        let n_simulated = all_instances.len();
        let n_detected = all_detection_results
            .iter()
            .filter(|(_, d)| d.detected)
            .count();

        log::info!("Pipeline complete: {}/{} detected", n_detected, n_simulated);

        SimulationResult {
            rate_summaries,
            efficiency_grid: last_grid,
            efficiency_grids,
            detection_results: all_detection_results,
            n_simulated,
            n_detected,
        }
    }
}
