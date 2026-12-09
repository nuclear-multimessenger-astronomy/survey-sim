use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use survey_sim::detection::DetectionCriteria;
use survey_sim::lightcurve::LightcurveModel;
use survey_sim::efficiency::{
    rates::{compute_rate_with_evolution, estimate_survey_omega},
    EfficiencyGrid, GridAxis,
};
use survey_sim::types::Cosmology;

use crate::py_detection::PyDetectionCriteria;
use crate::py_lightcurve::{PyBlastwaveModel, PyMetzgerKNModel, PyParametricModel, PythonCallbackModel};
use crate::py_population::*;
use crate::py_skymap::PySkymap;
use crate::py_survey::PySurveyStore;

/// Python wrapper for SimulationPipeline.
#[pyclass]
#[pyo3(name = "SimulationPipeline")]
pub struct PySimulationPipeline {
    survey: Py<PySurveyStore>,
    populations: Vec<PyObject>,
    models: HashMap<String, PyObject>,
    detection: Py<PyDetectionCriteria>,
    n_transients: usize,
    seed: u64,
    /// If set, apply flux-averaging stacking between lightcurve eval and detection.
    /// Multiple windows produce independent stacked measurements that are all
    /// combined for detection (e.g., [900, 3600] for 15-min + 1-hour stacks).
    stack_windows_s: Option<Vec<f64>>,
    /// Optional override for max rest-frame days after explosion to query (defaults to model.max_phase_days()).
    time_window_days: Option<f64>,
    skymap: Option<Py<PySkymap>>,
    trigger_mjd: Option<f64>,
    /// Optional unique labels parallel to `populations` (e.g. `["BNS", "NSBH"]`).
    population_labels: Option<Vec<String>>,
    /// Optional pre-survey explosion-time padding in days (`t_exp` drawn from `[mjd_min - pad, mjd_max]`).
    pre_survey_padding_days: f64,
}

#[pymethods]
impl PySimulationPipeline {
    #[new]
    #[pyo3(signature = (survey, populations, models, detection, n_transients=100000, seed=42, stack_windows_s=None, time_window_days=None, skymap=None, trigger_mjd=None, population_labels=None, pre_survey_padding_days=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        survey: Py<PySurveyStore>,
        populations: Vec<PyObject>,
        models: HashMap<String, PyObject>,
        detection: Py<PyDetectionCriteria>,
        n_transients: usize,
        seed: u64,
        stack_windows_s: Option<Vec<f64>>,
        time_window_days: Option<f64>,
        skymap: Option<Py<PySkymap>>,
        trigger_mjd: Option<f64>,
        population_labels: Option<Vec<String>>,
        pre_survey_padding_days: f64,
    ) -> Self {
        Self {
            survey,
            populations,
            models,
            detection,
            n_transients,
            seed,
            stack_windows_s,
            time_window_days,
            skymap,
            trigger_mjd,
            population_labels,
            pre_survey_padding_days: pre_survey_padding_days.max(0.0),
        }
    }

    /// Run the simulation pipeline.
    #[pyo3(signature = (include_undetected = false))]
    fn run(&self, py: Python<'_>, include_undetected: bool) -> PyResult<PySimulationResult> {
        let survey_ref = self.survey.borrow(py);
        let det_ref = self.detection.borrow(py);

        // We need to build the Rust pipeline from the Python objects.
        // First, reconstruct the survey store reference.
        // Since SimulationPipeline takes ownership, we need to reload observations.
        // For now, we'll build a simpler approach: re-extract from the Python objects.

        // Build detection criteria.
        let criteria = det_ref.inner.clone();

        // Build pipeline (we need the survey's inner data).
        // This requires the survey to be borrowed for the duration of the run.
        if let Some(ref labels) = self.population_labels {
            if labels.len() != self.populations.len() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "population_labels length ({}) must match populations length ({})",
                    labels.len(),
                    self.populations.len()
                )));
            }
        }

        let pad_days = self.pre_survey_padding_days.max(0.0);
        let mjd_min = survey_ref.inner.mjd_min - pad_days;
        let mjd_max = survey_ref.inner.mjd_max;

        // Build populations (accepting either population objects directly or `(label, pop)` 2-tuples).
        let mut rust_populations: Vec<Box<dyn survey_sim::population::PopulationGenerator>> =
            Vec::new();

        for (pop_idx, raw_entry) in self.populations.iter().enumerate() {
            let (tuple_label, pop_obj): (Option<String>, PyObject) =
                if let Ok((lbl, obj)) = raw_entry.extract::<(String, PyObject)>(py) {
                    (Some(lbl), obj)
                } else {
                    (None, raw_entry.clone_ref(py))
                };

            let explicit_label = tuple_label.or_else(|| {
                self.population_labels
                    .as_ref()
                    .and_then(|v| v.get(pop_idx).cloned())
            });

            let base_gen: Box<dyn survey_sim::population::PopulationGenerator> =
                if let Ok(kn) = pop_obj.extract::<PyRef<PyKilonovaPopulation>>(py) {
                    Box::new(kn.to_generator(mjd_min, mjd_max))
                } else if let Ok(fm) = pop_obj.extract::<PyRef<PyFixedMetzgerKilonovaPopulation>>(py) {
                    Box::new(fm.to_generator(mjd_min, mjd_max))
                } else if let Ok(bu) = pop_obj.extract::<PyRef<PyBu2026KilonovaPopulation>>(py) {
                    Box::new(bu.to_generator(mjd_min, mjd_max))
                } else if let Ok(fbu) = pop_obj.extract::<PyRef<PyFixedBu2026KilonovaPopulation>>(py) {
                    Box::new(fbu.to_generator(mjd_min, mjd_max))
                } else if let Ok(snia) = pop_obj.extract::<PyRef<PySupernovaIaPopulation>>(py) {
                    Box::new(snia.to_generator(mjd_min, mjd_max))
                } else if let Ok(snii) = pop_obj.extract::<PyRef<PySupernovaIIPopulation>>(py) {
                    Box::new(snii.to_generator(mjd_min, mjd_max))
                } else if let Ok(snibc) = pop_obj.extract::<PyRef<PySupernovaIbcPopulation>>(py) {
                    Box::new(snibc.to_generator(mjd_min, mjd_max))
                } else if let Ok(sniib) = pop_obj.extract::<PyRef<PySupernovaIIbPopulation>>(py) {
                    Box::new(sniib.to_generator(mjd_min, mjd_max))
                } else if let Ok(sniax) = pop_obj.extract::<PyRef<PySupernovaIaxPopulation>>(py) {
                    Box::new(sniax.to_generator(mjd_min, mjd_max))
                } else if let Ok(csm) = pop_obj.extract::<PyRef<PyCsmInteractionPopulation>>(py) {
                    Box::new(csm.to_generator(mjd_min, mjd_max))
                } else if let Ok(cocoon) = pop_obj.extract::<PyRef<PyShockedCocoonPopulation>>(py) {
                    Box::new(cocoon.to_generator(mjd_min, mjd_max))
                } else if let Ok(tde) = pop_obj.extract::<PyRef<PyTdePopulation>>(py) {
                    Box::new(tde.to_generator(mjd_min, mjd_max))
                } else if let Ok(fbot) = pop_obj.extract::<PyRef<PyFbotPopulation>>(py) {
                    Box::new(fbot.to_generator(mjd_min, mjd_max))
                } else if let Ok(ag) = pop_obj.extract::<PyRef<PyAfterglowPopulation>>(py) {
                    Box::new(ag.to_generator(mjd_min, mjd_max))
                } else if let Ok(grb) = pop_obj.extract::<PyRef<PyGrbPopulation>>(py) {
                    Box::new(grb.to_generator(mjd_min, mjd_max)?)
                } else if let Ok(grb_on) = pop_obj.extract::<PyRef<PyOnAxisGrbPopulation>>(py) {
                    Box::new(grb_on.to_generator(mjd_min, mjd_max)?)
                } else if let Ok(grb_off) = pop_obj.extract::<PyRef<PyOffAxisGrbPopulation>>(py) {
                    Box::new(grb_off.to_generator(mjd_min, mjd_max)?)
                } else {
                    return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                        "Unsupported population type",
                    ));
                };

            if let Some(lbl) = explicit_label {
                rust_populations.push(Box::new(
                    survey_sim::population::TransientPopulation::new(&lbl, base_gen),
                ));
            } else {
                rust_populations.push(base_gen);
            }
        }

        // Build models.
        let mut rust_models: HashMap<String, Box<dyn survey_sim::lightcurve::LightcurveModel>> =
            HashMap::new();

        for (name, model_obj) in &self.models {
            if let Ok(kn_model) = model_obj.extract::<PyRef<PyMetzgerKNModel>>(py) {
                rust_models.insert(name.clone(), Box::new(kn_model.to_model()));
            } else if let Ok(bw_model) = model_obj.extract::<PyRef<PyBlastwaveModel>>(py) {
                rust_models.insert(name.clone(), Box::new(bw_model.to_model()));
            } else if let Ok(param_model) = model_obj.extract::<PyRef<PyParametricModel>>(py) {
                rust_models.insert(name.clone(), Box::new(param_model.to_model()));
            } else {
                // Assume it's a Python callback model (e.g., fiestaEM).
                rust_models.insert(
                    name.clone(),
                    Box::new(PythonCallbackModel::new(model_obj.clone_ref(py))),
                );
            }
        }

        // We need to construct the pipeline, but it takes ownership of SurveyStore.
        // For the Python binding, we'll reconstruct by loading observations again,
        // or we can work around this by using the survey reference directly.
        // For simplicity, let's reconstruct the observations from the borrow.
        drop(survey_ref);
        drop(det_ref);

        // Unfortunately, SimulationPipeline takes ownership of SurveyStore.
        // For the Python API, we need to reconstruct. Let's modify the approach:
        // We'll run the pipeline phases manually using the borrowed survey.

        let survey_ref = self.survey.borrow(py);
        let survey = &survey_ref.inner;

        // Run simulation manually (simplified version that borrows survey).
        let stack_windows_s = self.stack_windows_s.clone();
        let time_window_days = self.time_window_days;
        let skymap_ref = self.skymap.as_ref().map(|s| s.borrow(py));
        let skymap = skymap_ref.as_ref().map(|s| &s.inner);
        let trigger_mjd = self.trigger_mjd;
        let result = py.allow_threads(|| {
            run_pipeline_borrowed(
                survey,
                &rust_populations,
                &rust_models,
                &criteria,
                self.n_transients,
                self.seed,
                stack_windows_s,
                time_window_days,
                include_undetected,
                skymap,
                trigger_mjd,
                pad_days,
            )
        });

        let survey_duration_years = survey_ref.inner.duration_years;
        let per_type_extras = result.per_type_extras.clone();
        Ok(PySimulationResult {
            n_simulated: result.n_simulated,
            n_detected: result.n_detected,
            n_undetected: result.n_undetected,
            rate_summaries: result
                .rate_summaries
                .iter()
                .enumerate()
                .map(|(i, rs)| {
                    let (n_sim, n_det, eff_vt) = per_type_extras
                        .get(i)
                        .copied()
                        .unwrap_or((0, 0, 0.0));
                    PyRateSummary {
                        transient_type: rs.transient_type.clone(),
                        volumetric_rate: rs.volumetric_rate,
                        detections_per_year: rs.detections_per_year,
                        detections_total: rs.detections_total,
                        overall_efficiency: rs.overall_efficiency,
                        n_simulated: n_sim,
                        n_detected: n_det,
                        z_max: rs.z_max,
                        survey_omega_sr: rs.survey_omega_sr,
                        survey_duration_years,
                        effective_vt_gpc3_yr: eff_vt,
                    }
                })
                .collect(),
            efficiency_grids: result.efficiency_grids,
            detected_sources: result
                .detected_sources
                .into_iter()
                .map(|ds| PyDetectedSource { data: ds })
                .collect(),
            undetected_sources: result
                .undetected_sources
                .into_iter()
                .map(|ds| PyDetectedSource { data: ds })
                .collect(),
        })
    }
}

/// Run the pipeline with a borrowed SurveyStore (avoids ownership issues).
fn run_pipeline_borrowed(
    survey: &survey_sim::survey::SurveyStore,
    populations: &[Box<dyn survey_sim::population::PopulationGenerator>],
    models: &HashMap<String, Box<dyn survey_sim::lightcurve::LightcurveModel>>,
    criteria: &DetectionCriteria,
    n_transients: usize,
    seed: u64,
    stack_windows_s: Option<Vec<f64>>,
    time_window_days: Option<f64>,
    include_undetected: bool,
    skymap: Option<&survey_sim::skymap::Skymap>,
    trigger_mjd: Option<f64>,
    pre_survey_padding_days: f64,
) -> PipelineResult {
    use rayon::prelude::*;
    use rand::SeedableRng;
    use std::time::Instant;

    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    let cosmo = survey_sim::types::Cosmology::default();

    let mut effective_criteria = criteria.clone();
    if let Some(ref ws) = stack_windows_s {
        if effective_criteria.stack_windows_s.is_empty() {
            effective_criteria.stack_windows_s = ws.clone();
        }
    }

    let pad_days = pre_survey_padding_days.max(0.0);
    let injection_duration_years = if survey.duration_years > 0.0 || pad_days > 0.0 {
        ((survey.mjd_max - (survey.mjd_min - pad_days)) / 365.25).max(0.0)
    } else {
        0.0
    };

    let mut total_simulated = 0usize;
    let mut total_detected = 0usize;
    let mut total_undetected = 0usize;
    let mut rate_summaries = Vec::new();
    // Parallel to `rate_summaries`: (n_simulated, n_detected, effective_vt_gpc3_yr).
    let mut per_type_extras: Vec<(usize, usize, f64)> = Vec::new();
    let mut efficiency_grids: HashMap<String, Vec<(f64, f64)>> = HashMap::new();
    let mut label_counts: HashMap<String, usize> = HashMap::new();
    let mut all_detected_sources: Vec<DetectedSourceData> = Vec::new();
    let mut all_undetected_sources: Vec<DetectedSourceData> = Vec::new();

    for (pop_idx, pop) in populations.iter().enumerate() {
        let mut instances = pop.generate(n_transients, &mut rng);
        if let Some(map) = skymap {
            map.place_instances(&mut instances, &cosmo, &mut rng);
        }
        if let Some(t_exp) = trigger_mjd {
            instances.iter_mut().for_each(|inst| inst.t_exp = t_exp);
        }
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

        let model = match models
            .get(&pop_label)
            .or_else(|| models.get(&base_label))
            .or_else(|| models.get(&type_name))
        {
            Some(m) => m,
            None => continue,
        };

        let pop_type = pop.transient_type();
        let default_window = time_window_days.unwrap_or_else(|| model.max_phase_days_for_type(pop_type));
        let t_phase1 = Instant::now();

        // Phase 1: Spatial matching (parallel).
        let min_gal_lat = effective_criteria.min_galactic_lat;
        let skip_low_b = !include_undetected && min_gal_lat > 0.0;
        let matched: Vec<(usize, Vec<usize>)> = instances
            .par_iter()
            .enumerate()
            .filter_map(|(i, inst)| {
                if skip_low_b && inst.coord.galactic_lat().abs() < min_gal_lat {
                    return None;
                }
                let time_window = if time_window_days.is_some() {
                    default_window
                } else {
                    model.max_phase_days_for_instance(inst)
                };
                // Look back 30 days before explosion for non-detection upper limits
                let mjd_min = inst.t_exp - 30.0;
                let mjd_max = inst.t_exp + time_window * (1.0 + inst.z);
                let obs_indices = survey.query(&inst.coord, mjd_min, mjd_max);
                if obs_indices.is_empty() {
                    None
                } else {
                    Some((i, obs_indices))
                }
            })
            .collect();

        eprintln!("[pipeline] Phase 1 spatial match: {:.1}s, {} matched of {} generated",
            t_phase1.elapsed().as_secs_f64(), matched.len(), instances.len());
        let t_phase2 = Instant::now();

        // Pre-filter matched transients with model-aware zero-false-negative detectability gate
        // unless saving undetected photometry. Parallelized over Rayon workers.
        let surviving_matched: Vec<&(usize, Vec<usize>)> = if !include_undetected {
            matched
                .par_iter()
                .filter(|(idx, obs_indices)| {
                    let inst = &instances[*idx];
                    survey_sim::detection::is_potentially_detectable_with_model(
                        inst,
                        obs_indices,
                        survey,
                        &effective_criteria,
                        Some(model.as_ref()),
                    )
                })
                .collect()
        } else {
            matched.iter().collect()
        };

        // Stream Phase 2 & Phase 3 in bounded chunks so large ensemble runs never materialize
        // hundreds of thousands of `LightcurveEvaluation` HashMaps simultaneously in RAM.
        const EVAL_CHUNK_SIZE: usize = 16_384;
        let post_only_eval = effective_criteria.stack_windows_s.is_empty();
        let use_unbinned_vt =
            skymap.is_none() && n_transients > 0 && pop.unbinned_vt_weight(0.0, &cosmo).is_some();

        let mut phase2_secs = 0.0_f64;
        let mut phase3_secs = 0.0_f64;
        let mut n_evaluations = 0usize;
        let mut det_flags = vec![false; instances.len()];
        let mut n_detected = 0usize;
        let mut sum_v_weights = 0.0_f64;

        let build_eval_inputs = |inst: &survey_sim::types::TransientInstance,
                                 obs_indices: &[usize]|
         -> (Vec<f64>, Vec<survey_sim::types::Band>) {
            let mut times = Vec::with_capacity(obs_indices.len());
            let mut bands = Vec::with_capacity(obs_indices.len());
            for &oi in obs_indices {
                let obs = survey.get(oi);
                if post_only_eval && obs.mjd < inst.t_exp {
                    continue;
                }
                times.push(obs.mjd);
                bands.push(obs.band.clone());
            }
            (times, bands)
        };

        let align_eval_to_obs = |inst: &survey_sim::types::TransientInstance,
                                 obs_indices: &[usize],
                                 mut eval: survey_sim::lightcurve::LightcurveEvaluation|
         -> survey_sim::lightcurve::LightcurveEvaluation {
            if !post_only_eval {
                return eval;
            }
            let n_total = obs_indices.len();
            let first_post = eval.apparent_mags.values().next().map_or(0, |v| v.len());
            if first_post == n_total {
                return eval;
            }
            let mut aligned = HashMap::with_capacity(eval.apparent_mags.len());
            for (band, post_mags) in eval.apparent_mags.drain() {
                let mut full = vec![99.0; n_total];
                let mut p_idx = 0usize;
                for (pos, &oi) in obs_indices.iter().enumerate() {
                    if survey.get(oi).mjd >= inst.t_exp {
                        if let Some(&m) = post_mags.get(p_idx) {
                            full[pos] = m;
                        }
                        p_idx += 1;
                    }
                }
                aligned.insert(band, full);
            }
            survey_sim::lightcurve::LightcurveEvaluation {
                apparent_mags: aligned,
                times_mjd: obs_indices.iter().map(|&oi| survey.get(oi).mjd).collect(),
            }
        };

        for chunk in surviving_matched.chunks(EVAL_CHUNK_SIZE) {
            let t_c2 = Instant::now();
            let evaluations: Vec<(
                usize,
                &Vec<usize>,
                survey_sim::lightcurve::LightcurveEvaluation,
            )> = if model.supports_batch() {
                let mut eval_items: Vec<(usize, &Vec<usize>, Vec<f64>, Vec<survey_sim::types::Band>)> =
                    Vec::with_capacity(chunk.len());
                let mut empty_evals: Vec<(
                    usize,
                    &Vec<usize>,
                    survey_sim::lightcurve::LightcurveEvaluation,
                )> = Vec::new();
                for &&(idx, ref obs_indices) in chunk {
                    let inst = &instances[idx];
                    let (times, bands) = build_eval_inputs(inst, obs_indices);
                    if times.is_empty() {
                        empty_evals.push((
                            idx,
                            obs_indices,
                            survey_sim::lightcurve::LightcurveEvaluation {
                                apparent_mags: HashMap::new(),
                                times_mjd: Vec::new(),
                            },
                        ));
                    } else {
                        eval_items.push((idx, obs_indices, times, bands));
                    }
                }

                let batch_instances: Vec<&survey_sim::types::TransientInstance> =
                    eval_items.iter().map(|(idx, _, _, _)| &instances[*idx]).collect();
                let times_refs: Vec<&[f64]> =
                    eval_items.iter().map(|(_, _, t, _)| t.as_slice()).collect();
                let bands_refs: Vec<&[survey_sim::types::Band]> =
                    eval_items.iter().map(|(_, _, _, b)| b.as_slice()).collect();

                let results = if batch_instances.is_empty() {
                    Vec::new()
                } else {
                    model.batch_evaluate(&batch_instances, &times_refs, &bands_refs)
                };

                let mut out: Vec<(
                    usize,
                    &Vec<usize>,
                    survey_sim::lightcurve::LightcurveEvaluation,
                )> = Vec::with_capacity(eval_items.len() + empty_evals.len());
                for ((idx, obs_indices, _, _), result) in
                    eval_items.into_iter().zip(results.into_iter())
                {
                    if let Ok(eval) = result {
                        out.push((idx, obs_indices, eval));
                    }
                }
                if !empty_evals.is_empty() {
                    out.extend(empty_evals);
                    out.sort_by_key(|(idx, _, _)| *idx);
                }
                out
            } else if model.requires_gil() {
                chunk
                    .iter()
                    .filter_map(|&&(idx, ref obs_indices)| {
                        let inst = &instances[idx];
                        let (times, bands) = build_eval_inputs(inst, obs_indices);
                        model
                            .evaluate(inst, &times, &bands)
                            .ok()
                            .map(|eval| (idx, obs_indices, eval))
                    })
                    .collect()
            } else {
                chunk
                    .par_iter()
                    .filter_map(|&&(idx, ref obs_indices)| {
                        let inst = &instances[idx];
                        let (times, bands) = build_eval_inputs(inst, obs_indices);
                        model
                            .evaluate(inst, &times, &bands)
                            .ok()
                            .map(|eval| (idx, obs_indices, eval))
                    })
                    .collect()
            };
            phase2_secs += t_c2.elapsed().as_secs_f64();
            n_evaluations += evaluations.len();

            let t_c3 = Instant::now();
            let detection_results: Vec<(
                usize,
                survey_sim::detection::DetectionResult,
                Vec<survey_sim::detection::PhotometryMeasurement>,
                Vec<(f64, f64, String)>,
            )> = evaluations
                .into_par_iter()
                .map(|(idx, obs_indices, eval)| {
                    let inst = &instances[idx];
                    let aligned_eval = align_eval_to_obs(inst, obs_indices, eval);
                    let obs_refs: Vec<&survey_sim::survey::SurveyObservation> =
                        obs_indices.iter().map(|&oi| survey.get(oi)).collect();
                    let depths: Vec<f64> = obs_indices
                        .iter()
                        .map(|&oi| survey.depth_at(oi, &inst.coord))
                        .collect();
                    let sample_seed =
                        survey_sim::detection::instance_noise_seed(seed, pop_idx, idx);
                    let (mut result, phot, non_det) =
                        survey_sim::detection::evaluate_detection_seeded_with_photometry(
                            &aligned_eval,
                            &obs_refs,
                            Some(&depths),
                            &effective_criteria,
                            Some(inst.t_exp),
                            Some(sample_seed),
                            include_undetected,
                        );
                    survey_sim::detection::apply_post_detection_cuts(
                        &mut result,
                        &inst.coord,
                        &effective_criteria,
                        sample_seed,
                    );
                    (idx, result, phot, non_det)
                })
                .collect();
            phase3_secs += t_c3.elapsed().as_secs_f64();

            for (idx, result, phot, non_detections) in detection_results {
                let inst = &instances[idx];
                if result.detected {
                    det_flags[idx] = true;
                    n_detected += 1;
                    if use_unbinned_vt {
                        if let Some(w) = pop.unbinned_vt_weight(inst.z, &cosmo) {
                            sum_v_weights += w;
                        }
                    }
                    let photometry: Vec<(f64, f64, f64, f64, String)> = phot
                        .into_iter()
                        .filter(|p| p.is_detected)
                        .map(|p| (p.mjd, p.observed_mag, p.mag_err, p.model_mag, p.band))
                        .collect();
                    if !photometry.is_empty() {
                        all_detected_sources.push(DetectedSourceData {
                            true_params: inst.model_params.clone(),
                            z: inst.z,
                            ra: inst.coord.ra,
                            dec: inst.coord.dec,
                            mw_extinction_av: inst.mw_extinction_av,
                            host_extinction_av: inst.host_extinction_av,
                            peak_abs_mag: inst.peak_abs_mag,
                            t_exp: inst.t_exp,
                            transient_type: pop_label.clone(),
                            photometry,
                            non_detections,
                        });
                    }
                } else if include_undetected {
                    let photometry: Vec<(f64, f64, f64, f64, String)> = phot
                        .into_iter()
                        .map(|p| (p.mjd, p.observed_mag, p.mag_err, p.model_mag, p.band))
                        .collect();
                    if !photometry.is_empty() || !non_detections.is_empty() {
                        all_undetected_sources.push(DetectedSourceData {
                            true_params: inst.model_params.clone(),
                            z: inst.z,
                            ra: inst.coord.ra,
                            dec: inst.coord.dec,
                            mw_extinction_av: inst.mw_extinction_av,
                            host_extinction_av: inst.host_extinction_av,
                            peak_abs_mag: inst.peak_abs_mag,
                            t_exp: inst.t_exp,
                            transient_type: pop_label.clone(),
                            photometry,
                            non_detections,
                        });
                        total_undetected += 1;
                    }
                }
            }
        }

        eprintln!(
            "[pipeline] Phase 2 lightcurve eval: {:.1}s, {} evaluations",
            phase2_secs, n_evaluations
        );
        eprintln!("[pipeline] Phase 3 detection: {:.1}s", phase3_secs);
        let _ = t_phase2;

        let overall_eff = n_detected as f64 / n_transients.max(1) as f64;

        let actual_z_max = instances.iter().map(|i| i.z).fold(0.0f64, f64::max);
        let pop_z_max = pop.z_max().max(actual_z_max);

        // Build a 1-D z efficiency grid for diagnostics and catalog/skymap fallback.
        const N_Z_BINS: usize = 20;
        let z_axis_max = (pop_z_max * 1.05).max(1e-6);
        let mut grid = EfficiencyGrid::new(vec![GridAxis::uniform(
            "z", 0.0, z_axis_max, N_Z_BINS,
        )]);
        for (i, inst) in instances.iter().enumerate() {
            let mut vals = HashMap::new();
            vals.insert("z".to_string(), inst.z);
            grid.record(&vals, det_flags[i]);
        }

        let survey_omega_sr = estimate_survey_omega(survey.n_pixels(), survey.nside());
        let omega_full_sky = 4.0 * std::f64::consts::PI;
        let eff_vs_z = grid.marginalize_over("z").unwrap_or_default();
        efficiency_grids.insert(pop_label.clone(), eff_vs_z.clone());

        // Exact unbinned Horvitz-Thompson Monte Carlo <VT> estimator
        // (Horvitz & Thompson 1952; Tiwari 2018) for isotropic comoving draws.
        // Suppresses spurious 4*pi volumetric <VT> when a GW skymap localization overrides
        // sky coordinates and luminosity distances (`effective_vt_gpc3_yr = 0.0`).
        let effective_vt_gpc3_yr = if skymap.is_some() {
            0.0
        } else if use_unbinned_vt {
            injection_duration_years * sum_v_weights / n_transients as f64
        } else {
            compute_rate_with_evolution(&eff_vs_z, 1.0, omega_full_sky, &cosmo, |z| {
                pop.rate_evolution(z)
            }) * injection_duration_years
        };
        let detections_total = if skymap.is_some() {
            0.0
        } else {
            pop.volumetric_rate() * effective_vt_gpc3_yr
        };
        let detections_per_year = if skymap.is_none() && survey.duration_years > 0.0 {
            detections_total / survey.duration_years
        } else {
            0.0
        };

        rate_summaries.push(survey_sim::efficiency::rates::RateSummary {
            transient_type: pop_label.clone(),
            volumetric_rate: pop.volumetric_rate(),
            detections_per_year,
            detections_total,
            overall_efficiency: overall_eff,
            survey_omega_sr,
            z_max: pop_z_max,
            recovery: None,
        });
        per_type_extras.push((n_transients, n_detected, effective_vt_gpc3_yr));

        total_simulated += n_transients;
        total_detected += n_detected;
    }

    PipelineResult {
        n_simulated: total_simulated,
        n_detected: total_detected,
        n_undetected: total_undetected,
        rate_summaries,
        per_type_extras,
        efficiency_grids,
        detected_sources: all_detected_sources,
        undetected_sources: all_undetected_sources,
    }
}

struct PipelineResult {
    n_simulated: usize,
    n_detected: usize,
    n_undetected: usize,
    rate_summaries: Vec<survey_sim::efficiency::rates::RateSummary>,
    /// Parallel to `rate_summaries`: (n_simulated, n_detected, effective_vt_gpc3_yr).
    per_type_extras: Vec<(usize, usize, f64)>,
    /// Per-population marginalized `(z_center, efficiency)` curves keyed by population label.
    efficiency_grids: HashMap<String, Vec<(f64, f64)>>,
    detected_sources: Vec<DetectedSourceData>,
    undetected_sources: Vec<DetectedSourceData>,
}

/// Per-detected-source photometry and ground truth.
#[derive(Clone)]
struct DetectedSourceData {
    /// True model parameters.
    true_params: HashMap<String, f64>,
    /// True redshift.
    z: f64,
    /// True sky right ascension (deg).
    ra: f64,
    /// True sky declination (deg).
    dec: f64,
    /// Milky Way V-band extinction A_V (mag).
    mw_extinction_av: f64,
    /// Host-galaxy rest-frame V-band extinction A_V (mag).
    host_extinction_av: f64,
    /// True peak absolute magnitude.
    peak_abs_mag: f64,
    /// True explosion MJD.
    t_exp: f64,
    /// Transient type name.
    transient_type: String,
    /// Observed photometry: (mjd, observed_mag, mag_err, model_mag, band_name).
    photometry: Vec<(f64, f64, f64, f64, String)>,
    /// Non-detections (upper limits): (mjd, depth_mag, band_name).
    non_detections: Vec<(f64, f64, String)>,
}

/// Python-visible detected source with photometry and truth.
#[pyclass]
#[pyo3(name = "DetectedSource")]
#[derive(Clone)]
pub struct PyDetectedSource {
    data: DetectedSourceData,
}

#[pymethods]
impl PyDetectedSource {
    /// True model parameters as a dict.
    #[getter]
    fn true_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.data.true_params {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    #[getter]
    fn z(&self) -> f64 { self.data.z }

    #[getter]
    fn ra(&self) -> f64 { self.data.ra }

    #[getter]
    fn dec(&self) -> f64 { self.data.dec }

    #[getter]
    fn mw_extinction_av(&self) -> f64 { self.data.mw_extinction_av }

    #[getter]
    fn host_extinction_av(&self) -> f64 { self.data.host_extinction_av }

    #[getter]
    fn peak_abs_mag(&self) -> f64 { self.data.peak_abs_mag }

    #[getter]
    fn t_exp(&self) -> f64 { self.data.t_exp }

    #[getter]
    fn transient_type(&self) -> &str { &self.data.transient_type }

    /// Number of photometric observations.
    #[getter]
    fn n_obs(&self) -> usize { self.data.photometry.len() }

    /// Noiseless post-extinction model apparent magnitudes aligned with `photometry()`.
    #[getter]
    fn model_mags(&self) -> Vec<f64> {
        self.data.photometry.iter().map(|p| p.3).collect()
    }

    /// Photometry as (times, mags, mag_errs, bands) tuple of lists.
    fn photometry<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
        let times: Vec<f64> = self.data.photometry.iter().map(|p| p.0).collect();
        let mags: Vec<f64> = self.data.photometry.iter().map(|p| p.1).collect();
        let errs: Vec<f64> = self.data.photometry.iter().map(|p| p.2).collect();
        let bands: Vec<&str> = self.data.photometry.iter().map(|p| p.4.as_str()).collect();
        Ok((times, mags, errs, bands).into_pyobject(py)?.into())
    }

    /// Non-detections (upper limits) as (times, depths, bands) tuple of lists.
    fn non_detections<'py>(&self, py: Python<'py>) -> PyResult<PyObject> {
        let times: Vec<f64> = self.data.non_detections.iter().map(|p| p.0).collect();
        let depths: Vec<f64> = self.data.non_detections.iter().map(|p| p.1).collect();
        let bands: Vec<&str> = self.data.non_detections.iter().map(|p| p.2.as_str()).collect();
        Ok((times, depths, bands).into_pyobject(py)?.into())
    }

    /// Number of non-detection upper limits.
    #[getter]
    fn n_non_detections(&self) -> usize { self.data.non_detections.len() }

    fn __repr__(&self) -> String {
        format!(
            "DetectedSource(type={}, z={:.3}, n_obs={}, bands={})",
            self.data.transient_type, self.data.z, self.data.photometry.len(),
            {
                let mut bs: Vec<&str> = self.data.photometry.iter().map(|p| p.4.as_str()).collect();
                bs.sort();
                bs.dedup();
                bs.join(",")
            }
        )
    }
}

/// Python result from the simulation pipeline.
#[pyclass]
#[pyo3(name = "SimulationResult")]
pub struct PySimulationResult {
    #[pyo3(get)]
    pub n_simulated: usize,
    #[pyo3(get)]
    pub n_detected: usize,
    #[pyo3(get)]
    pub n_undetected: usize,
    #[pyo3(get)]
    pub rate_summaries: Vec<PyRateSummary>,
    #[pyo3(get)]
    pub efficiency_grids: HashMap<String, Vec<(f64, f64)>>,
    pub detected_sources: Vec<PyDetectedSource>,
    #[pyo3(get)]
    pub undetected_sources: Vec<PyDetectedSource>,
}

#[pymethods]
impl PySimulationResult {
    /// Number of detected sources with photometry.
    #[getter]
    fn n_sources(&self) -> usize {
        self.detected_sources.len()
    }

    /// Get a detected source by index.
    fn get_source(&self, index: usize) -> PyResult<PyDetectedSource> {
        self.detected_sources
            .get(index)
            .cloned()
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("source index out of range"))
    }

    /// Get all detected sources as a list.
    fn sources(&self) -> Vec<PyDetectedSource> {
        self.detected_sources.clone()
    }

    fn __repr__(&self) -> String {
        if self.n_undetected > 0 || !self.undetected_sources.is_empty() {
            format!(
                "SimulationResult(n_simulated={}, n_detected={}, n_undetected={}, efficiency={:.4}, sources={})",
                self.n_simulated,
                self.n_detected,
                self.n_undetected,
                self.n_detected as f64 / self.n_simulated.max(1) as f64,
                self.detected_sources.len(),
            )
        } else {
            format!(
                "SimulationResult(n_simulated={}, n_detected={}, efficiency={:.4}, sources={})",
                self.n_simulated,
                self.n_detected,
                self.n_detected as f64 / self.n_simulated.max(1) as f64,
                self.detected_sources.len(),
            )
        }
    }

    /// Multi-line summary used by `print(result)`.
    fn __str__(&self) -> String {
        let mut s = if self.n_undetected > 0 || !self.undetected_sources.is_empty() {
            format!(
                "SimulationResult\n  n_simulated: {}\n  n_detected:  {}\n  n_undetected: {}\n  efficiency:  {:.4}\n  sources:     {}\n",
                self.n_simulated,
                self.n_detected,
                self.n_undetected,
                self.n_detected as f64 / self.n_simulated.max(1) as f64,
                self.detected_sources.len(),
            )
        } else {
            format!(
                "SimulationResult\n  n_simulated: {}\n  n_detected:  {}\n  efficiency:  {:.4}\n  sources:     {}\n",
                self.n_simulated,
                self.n_detected,
                self.n_detected as f64 / self.n_simulated.max(1) as f64,
                self.detected_sources.len(),
            )
        };
        if !self.rate_summaries.is_empty() {
            s.push_str("  rate_summaries:\n");
            for rs in &self.rate_summaries {
                s.push_str(&format!(
                    "    {} : rate={:.3e} Gpc^-3/yr, eff={:.4}, det/yr={:.3e}, det_total={:.3e} (T={:.2} yr, omega={:.3e} sr)\n",
                    rs.transient_type,
                    rs.volumetric_rate,
                    rs.overall_efficiency,
                    rs.detections_per_year,
                    rs.detections_total,
                    rs.survey_duration_years,
                    rs.survey_omega_sr,
                ));
            }
        }
        s
    }

    /// Analyze imposter contamination and detection efficiency for this simulation result.
    ///
    /// Finds the summary matching `signal_type` (default "Kilonova") and treats all
    /// other simulated transient populations as contaminating imposters.
    #[pyo3(signature = (signal_type="Kilonova", default_sys_err=0.20, followup_budget=None))]
    pub fn analyze_imposters(
        &self,
        signal_type: &str,
        default_sys_err: f64,
        followup_budget: Option<f64>,
    ) -> PyResult<crate::py_rates::PyKilonovaImposterAnalysis> {
        let signal_summary = self
            .rate_summaries
            .iter()
            .find(|rs| rs.transient_type == signal_type)
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Signal transient type '{}' not found in simulation rate summaries. Available types: {:?}",
                    signal_type,
                    self.rate_summaries.iter().map(|rs| &rs.transient_type).collect::<Vec<_>>()
                ))
            })?;

        let imposter_summaries: Vec<PyRateSummary> = self
            .rate_summaries
            .iter()
            .filter(|rs| rs.transient_type != signal_type)
            .cloned()
            .collect();

        signal_summary.analyze_imposters(None, Some(imposter_summaries), default_sys_err, followup_budget)
    }
}

/// Python rate summary.
#[pyclass]
#[pyo3(name = "RateSummary")]
#[derive(Clone)]
pub struct PyRateSummary {
    /// Transient type name (e.g. "Kilonova", "SNIa", "Afterglow").
    #[pyo3(get)]
    pub transient_type: String,
    /// Assumed volumetric rate in Gpc^-3 yr^-1 (echoes the input rate).
    #[pyo3(get)]
    pub volumetric_rate: f64,
    /// Expected detections per year:
    ///     R_vol × 4π × ∫ eff(z) × dV/dz / (1+z) dz
    #[pyo3(get)]
    pub detections_per_year: f64,
    /// `detections_per_year × survey_duration_years`.
    #[pyo3(get)]
    pub detections_total: f64,
    /// Fraction of simulated transients that were detected (`n_detected / n_simulated`).
    #[pyo3(get)]
    pub overall_efficiency: f64,
    /// Number of MC transients simulated for this population.
    #[pyo3(get)]
    pub n_simulated: usize,
    /// Number of MC transients detected for this population.
    #[pyo3(get)]
    pub n_detected: usize,
    /// Maximum redshift drawn for this population.
    #[pyo3(get)]
    pub z_max: f64,
    /// Survey solid angle in steradians (from the HEALPix-pixel footprint).
    #[pyo3(get)]
    pub survey_omega_sr: f64,
    /// Survey duration in years (mjd_max - mjd_min) / 365.25.
    #[pyo3(get)]
    pub survey_duration_years: f64,
    /// Effective volume-time (Gpc^3 yr) at unit volumetric rate:
    ///     VT_eff = T × 4π × ∫ eff(z) × dV/dz / (1+z) dz.
    /// `detections_total = volumetric_rate × effective_vt_gpc3_yr`.
    /// Used by `upper_limit()` to compute Poisson rate upper limits.
    #[pyo3(get)]
    pub effective_vt_gpc3_yr: f64,
}

#[pymethods]
impl PyRateSummary {
    fn __repr__(&self) -> String {
        format!(
            "RateSummary(type={}, rate={:.3e} Gpc^-3/yr, n_sim={}, n_det={}, \
             eff={:.4}, det/yr={:.3e}, det_total={:.3e}, \
             z_max={:.2}, omega_sr={:.3e}, T={:.2} yr, VT_eff={:.3e} Gpc^3 yr)",
            self.transient_type,
            self.volumetric_rate,
            self.n_simulated,
            self.n_detected,
            self.overall_efficiency,
            self.detections_per_year,
            self.detections_total,
            self.z_max,
            self.survey_omega_sr,
            self.survey_duration_years,
            self.effective_vt_gpc3_yr,
        )
    }

    /// Compute a Poisson rate upper limit at the given confidence level.
    ///
    /// `n_observed` is the number of events *actually observed* in real data.
    /// It defaults to 0, which gives the projected upper limit for a survey
    /// non-detection — the standard "if we run this survey and see nothing,
    /// what rate can we exclude?" forecast: R_upper = -ln(1 - CL) / VT_eff.
    ///
    /// NOTE: do not pass the simulated `n_detected` here. That count is drawn
    /// at the *assumed* input `volumetric_rate` and only serves to measure the
    /// efficiency (which is already folded into `effective_vt_gpc3_yr`); using
    /// it as the observed count conflates the forecast with the assumed rate
    /// and inflates the limit.
    ///
    /// Returns a `RateUpperLimit` with `rate_upper` in Gpc^-3 yr^-1.
    #[pyo3(signature = (confidence_level=0.90, n_observed=0))]
    fn upper_limit(&self, confidence_level: f64, n_observed: u64) -> PyRateUpperLimit {
        let n_upper = survey_sim::efficiency::rates::poisson_upper_limit(
            n_observed,
            confidence_level,
        );
        let rate_upper = if self.effective_vt_gpc3_yr > 0.0 {
            n_upper / self.effective_vt_gpc3_yr
        } else {
            f64::INFINITY
        };
        PyRateUpperLimit {
            transient_type: self.transient_type.clone(),
            n_observed,
            confidence_level,
            n_upper,
            effective_vt_gpc3_yr: self.effective_vt_gpc3_yr,
            rate_upper,
            survey_duration_years: self.survey_duration_years,
            survey_omega_sr: self.survey_omega_sr,
        }
    }

    /// Analyze kilonova imposter contamination and detection efficiency.
    #[pyo3(signature = (imposter_counts=None, imposter_summaries=None, default_sys_err=0.20, followup_budget=None))]
    pub fn analyze_imposters(
        &self,
        imposter_counts: Option<Vec<(String, f64, Option<f64>)>>,
        imposter_summaries: Option<Vec<PyRateSummary>>,
        default_sys_err: f64,
        followup_budget: Option<f64>,
    ) -> PyResult<crate::py_rates::PyKilonovaImposterAnalysis> {
        let kn_signal = survey_sim::efficiency::imposters::KilonovaSignal::new(
            &self.transient_type,
            self.volumetric_rate,
            self.detections_total,
            self.effective_vt_gpc3_yr,
            self.overall_efficiency,
        );

        let mut imp_pops = Vec::new();

        if let Some(counts) = imposter_counts {
            for (name, count, sys_err) in counts {
                imp_pops.push(survey_sim::efficiency::imposters::ImposterPopulation::from_count(
                    &name,
                    count,
                    sys_err.unwrap_or(default_sys_err),
                ));
            }
        }

        if let Some(summaries) = imposter_summaries {
            for summary in summaries {
                imp_pops.push(survey_sim::efficiency::imposters::ImposterPopulation::from_count(
                    &summary.transient_type,
                    summary.detections_total,
                    default_sys_err,
                ));
            }
        }

        let mut analysis = survey_sim::efficiency::imposters::KilonovaImposterAnalysis::new(
            kn_signal,
            imp_pops,
        );

        if let Some(budget) = followup_budget {
            analysis = analysis.with_followup_budget(budget);
        }

        Ok(crate::py_rates::PyKilonovaImposterAnalysis { inner: analysis })
    }
}

/// Poisson upper limit on a volumetric rate.
///
/// Result of `PyRateSummary.upper_limit(cl, n_observed)`. The count limit is the
/// exact (Garwood) one-sided Poisson upper limit; for n_observed = 0 this is
/// R_upper = -ln(1 - CL) / VT_eff.
#[pyclass]
#[pyo3(name = "RateUpperLimit")]
#[derive(Clone)]
pub struct PyRateUpperLimit {
    #[pyo3(get)]
    pub transient_type: String,
    /// Observed detection count used as `n` in the Poisson formula.
    #[pyo3(get)]
    pub n_observed: u64,
    /// Confidence level in [0, 1], e.g. 0.90 for 90% CL.
    #[pyo3(get)]
    pub confidence_level: f64,
    /// Poisson upper limit on count at this CL.
    #[pyo3(get)]
    pub n_upper: f64,
    /// Effective volume-time in Gpc^3 yr (T × 4π × ∫ eff(z) dV/dz/(1+z) dz).
    #[pyo3(get)]
    pub effective_vt_gpc3_yr: f64,
    /// Upper limit on volumetric rate in Gpc^-3 yr^-1.
    #[pyo3(get)]
    pub rate_upper: f64,
    #[pyo3(get)]
    pub survey_duration_years: f64,
    #[pyo3(get)]
    pub survey_omega_sr: f64,
}

#[pymethods]
impl PyRateUpperLimit {
    fn __repr__(&self) -> String {
        format!(
            "RateUpperLimit(type={}, N={}, CL={:.0}%, R_upper={:.3e} Gpc^-3/yr, \
             N_upper={:.3}, VT_eff={:.3e} Gpc^3 yr)",
            self.transient_type,
            self.n_observed,
            self.confidence_level * 100.0,
            self.rate_upper,
            self.n_upper,
            self.effective_vt_gpc3_yr,
        )
    }
}

/// Python wrapper for ToO simulation results.
#[pyclass]
#[pyo3(name = "TooSimulationResult")]
pub struct PyTooSimulationResult {
    #[pyo3(get)]
    pub strategy_name: String,
    #[pyo3(get)]
    pub n_events: usize,
    #[pyo3(get)]
    pub n_detected: usize,
    #[pyo3(get)]
    pub efficiency: f64,
    /// Per-event detection flags (parallel to input events).
    #[pyo3(get)]
    pub detected: Vec<bool>,
    /// Per-event distances in Mpc.
    #[pyo3(get)]
    pub distances: Vec<f64>,
    /// Per-event area_90 in sq deg.
    #[pyo3(get)]
    pub areas_90: Vec<f64>,
    /// Per-event number of detections.
    #[pyo3(get)]
    pub n_detections_per_event: Vec<usize>,
}

#[pymethods]
impl PyTooSimulationResult {
    fn __repr__(&self) -> String {
        format!(
            "TooSimulationResult(strategy='{}', events={}, detected={}, efficiency={:.3})",
            self.strategy_name, self.n_events, self.n_detected, self.efficiency,
        )
    }
}

/// Run a targeted ToO simulation for GW events.
///
/// For each BNS/NSBH event, places a kilonova at the event's true position
/// and evaluates detection with the given ToO strategy.
///
/// Args:
///     events: List of GwEvent objects from load_gw_events().
///     strategy: Strategy name ("rubin_gold", "rubin_silver", "ztf", "ultrasat", "uvex").
///     population: A population generator for KN parameters.
///     model: A lightcurve model (e.g., MetzgerKNModel).
///     detection: Detection criteria.
///     trigger_mjd: MJD to use as the explosion/trigger time (default: 60000.0).
///     include_bbh: Whether to include BBH events (default: false).
#[pyfunction]
#[pyo3(signature = (events, strategy, population, model, detection, trigger_mjd=60000.0, include_bbh=false))]
pub fn run_too_simulation(
    py: Python<'_>,
    events: Vec<PyRef<crate::py_survey::PyGwEvent>>,
    strategy: &str,
    population: PyObject,
    model: PyObject,
    detection: PyRef<PyDetectionCriteria>,
    trigger_mjd: f64,
    include_bbh: bool,
) -> PyResult<PyTooSimulationResult> {
    // Convert GwEvents.
    let gw_events: Vec<survey_sim::survey::observing_scenario::GwEvent> =
        events.iter().map(|e| e.inner.clone()).collect();

    // Get the strategy.
    let too_strategy = survey_sim::survey::too::builtin_strategy(strategy)
        .ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown ToO strategy '{}'. Available: rubin_gold, rubin_silver, ztf, ultrasat, uvex",
                strategy
            ))
        })?;

    // Build Rust population.
    let mjd_min = trigger_mjd - 1.0;
    let mjd_max = trigger_mjd + 365.25;
    let rust_pop: Box<dyn survey_sim::population::PopulationGenerator> =
        if let Ok(kn) = population.extract::<PyRef<PyKilonovaPopulation>>(py) {
            Box::new(kn.to_generator(mjd_min, mjd_max))
        } else if let Ok(fm) = population.extract::<PyRef<PyFixedMetzgerKilonovaPopulation>>(py) {
            Box::new(fm.to_generator(mjd_min, mjd_max))
        } else if let Ok(bu) = population.extract::<PyRef<PyBu2026KilonovaPopulation>>(py) {
            Box::new(bu.to_generator(mjd_min, mjd_max))
        } else if let Ok(fbu) = population.extract::<PyRef<PyFixedBu2026KilonovaPopulation>>(py) {
            Box::new(fbu.to_generator(mjd_min, mjd_max))
        } else {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "Unsupported population type for ToO simulation",
            ));
        };

    // Build Rust model.
    let rust_model: Box<dyn survey_sim::lightcurve::LightcurveModel> =
        if let Ok(kn_model) = model.extract::<PyRef<PyMetzgerKNModel>>(py) {
            Box::new(kn_model.to_model())
        } else if let Ok(bw_model) = model.extract::<PyRef<PyBlastwaveModel>>(py) {
            Box::new(bw_model.to_model())
        } else if let Ok(param_model) = model.extract::<PyRef<PyParametricModel>>(py) {
            Box::new(param_model.to_model())
        } else {
            Box::new(PythonCallbackModel::new(model.clone_ref(py)))
        };

    let criteria = detection.inner.clone();

    // Run the simulation (release GIL for Rust models).
    let result = if rust_model.requires_gil() {
        survey_sim::pipeline::too::run_too_simulation(
            &gw_events,
            too_strategy.as_ref(),
            rust_pop.as_ref(),
            rust_model.as_ref(),
            &criteria,
            trigger_mjd,
            include_bbh,
        )
    } else {
        py.allow_threads(|| {
            survey_sim::pipeline::too::run_too_simulation(
                &gw_events,
                too_strategy.as_ref(),
                rust_pop.as_ref(),
                rust_model.as_ref(),
                &criteria,
                trigger_mjd,
                include_bbh,
            )
        })
    };

    Ok(PyTooSimulationResult {
        strategy_name: result.strategy_name,
        n_events: result.n_events,
        n_detected: result.n_detected,
        efficiency: result.efficiency,
        detected: result.event_results.iter().map(|r| r.detection.detected).collect(),
        distances: result.event_results.iter().map(|r| r.event.distance_mpc).collect(),
        areas_90: result.event_results.iter().map(|r| r.event.area_90).collect(),
        n_detections_per_event: result.event_results.iter().map(|r| r.detection.n_detections).collect(),
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySimulationPipeline>()?;
    m.add_class::<PySimulationResult>()?;
    m.add_class::<PyDetectedSource>()?;
    m.add_class::<PyRateSummary>()?;
    m.add_class::<PyRateUpperLimit>()?;
    m.add_class::<PyTooSimulationResult>()?;
    m.add_function(wrap_pyfunction!(run_too_simulation, m)?)?;
    Ok(())
}
