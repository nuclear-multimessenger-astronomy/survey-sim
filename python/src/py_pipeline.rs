use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use survey_sim::detection::DetectionCriteria;
use survey_sim::efficiency::{
    rates::{compute_rate_with_evolution, estimate_survey_omega},
    EfficiencyGrid, GridAxis,
};

use crate::py_detection::PyDetectionCriteria;
use crate::py_lightcurve::{PyBlastwaveModel, PyMetzgerKNModel, PyParametricModel, PythonCallbackModel};
use crate::py_population::*;
use crate::py_skymap::PySkymap;
use crate::py_survey::PySurveyStore;

/// Extract a supported Rust `PopulationGenerator` from a Python population object.
fn extract_population_generator(
    py: Python<'_>,
    pop_obj: &PyObject,
    mjd_min: f64,
    mjd_max: f64,
) -> PyResult<Box<dyn survey_sim::population::PopulationGenerator>> {
    if let Ok(kn) = pop_obj.extract::<PyRef<PyKilonovaPopulation>>(py) {
        Ok(Box::new(kn.to_generator(mjd_min, mjd_max)))
    } else if let Ok(fm) = pop_obj.extract::<PyRef<PyFixedMetzgerKilonovaPopulation>>(py) {
        Ok(Box::new(fm.to_generator(mjd_min, mjd_max)))
    } else if let Ok(bu) = pop_obj.extract::<PyRef<PyBu2026KilonovaPopulation>>(py) {
        Ok(Box::new(bu.to_generator(mjd_min, mjd_max)))
    } else if let Ok(fbu) = pop_obj.extract::<PyRef<PyFixedBu2026KilonovaPopulation>>(py) {
        Ok(Box::new(fbu.to_generator(mjd_min, mjd_max)))
    } else if let Ok(snia) = pop_obj.extract::<PyRef<PySupernovaIaPopulation>>(py) {
        Ok(Box::new(snia.to_generator(mjd_min, mjd_max)))
    } else if let Ok(snii) = pop_obj.extract::<PyRef<PySupernovaIIPopulation>>(py) {
        Ok(Box::new(snii.to_generator(mjd_min, mjd_max)))
    } else if let Ok(snibc) = pop_obj.extract::<PyRef<PySupernovaIbcPopulation>>(py) {
        Ok(Box::new(snibc.to_generator(mjd_min, mjd_max)))
    } else if let Ok(sniib) = pop_obj.extract::<PyRef<PySupernovaIIbPopulation>>(py) {
        Ok(Box::new(sniib.to_generator(mjd_min, mjd_max)))
    } else if let Ok(sniax) = pop_obj.extract::<PyRef<PySupernovaIaxPopulation>>(py) {
        Ok(Box::new(sniax.to_generator(mjd_min, mjd_max)))
    } else if let Ok(csm) = pop_obj.extract::<PyRef<PyCsmInteractionPopulation>>(py) {
        Ok(Box::new(csm.to_generator(mjd_min, mjd_max)))
    } else if let Ok(cocoon) = pop_obj.extract::<PyRef<PyShockedCocoonPopulation>>(py) {
        Ok(Box::new(cocoon.to_generator(mjd_min, mjd_max)))
    } else if let Ok(tde) = pop_obj.extract::<PyRef<PyTdePopulation>>(py) {
        Ok(Box::new(tde.to_generator(mjd_min, mjd_max)))
    } else if let Ok(fbot) = pop_obj.extract::<PyRef<PyFbotPopulation>>(py) {
        Ok(Box::new(fbot.to_generator(mjd_min, mjd_max)))
    } else if let Ok(ag) = pop_obj.extract::<PyRef<PyAfterglowPopulation>>(py) {
        Ok(Box::new(ag.to_generator(mjd_min, mjd_max)))
    } else if let Ok(grb) = pop_obj.extract::<PyRef<PyGrbPopulation>>(py) {
        Ok(Box::new(grb.to_generator(mjd_min, mjd_max)?))
    } else if let Ok(grb_on) = pop_obj.extract::<PyRef<PyOnAxisGrbPopulation>>(py) {
        Ok(Box::new(grb_on.to_generator(mjd_min, mjd_max)?))
    } else if let Ok(grb_off) = pop_obj.extract::<PyRef<PyOffAxisGrbPopulation>>(py) {
        Ok(Box::new(grb_off.to_generator(mjd_min, mjd_max)?))
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "Unsupported population type",
        ))
    }
}

/// Multi-threaded 3-phase Monte Carlo survey simulation pipeline.
///
/// Orchestrates (1) HEALPix + MOC spatial-temporal matching, (2) zero-false-negative
/// pre-filtering and light-curve evaluation (native parallel Rust via Rayon or batched
/// columnar arrays for Python/JAX callbacks with CPython's GIL released between phases),
/// and (3) linear-flux noise simulation, stacking, and exact unbinned Horvitz-Thompson
/// ``<VT>`` rate estimation (Horvitz & Thompson 1952, https://doi.org/10.1080/01621459.1952.10483446;
/// Tiwari 2018, CQG 35, 145009, https://ui.adsabs.harvard.edu/abs/2018CQGra..35n5009T/abstract).
///
/// Parameters
/// ----------
/// survey : SurveyStore
///     Spatially-indexed survey observations.
/// populations : list
///     Population generator objects (or ``(label, pop)`` 2-tuples) to inject.
/// models : dict[str, object]
///     Mapping from population label or transient type name to a light-curve model.
/// detection : DetectionCriteria
///     Flux SNR and light-curve selection criteria.
/// n_transients : int, default 100000
///     Number of simulated transients drawn per population.
/// seed : int, default 42
///     Master RNG seed for deterministic population and per-source noise streams.
/// stack_windows_s : list[float] or None, default None
///     Optional flux co-addition window durations (s) evaluated independently per visit cluster.
/// time_window_days : float or None, default None
///     Rest-frame light-curve duration override (days); defaults to ``model.max_phase_days()``.
/// skymap : Skymap or None, default None
///     Optional 2D/3D gravitational-wave skymap overriding isotropic sky/distance draws.
/// trigger_mjd : float or None, default None
///     Optional fixed explosion/trigger epoch (MJD) overriding uniform draws.
/// population_labels : list[str] or None, default None
///     Optional explicit labels parallel to ``populations``.
/// pre_survey_padding_days : float, default 0.0
///     Pre-survey explosion padding in days (``t_exp`` drawn over ``[mjd_min - pad, mjd_max]``).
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

fn extract_lightcurve_model(
    py: Python<'_>,
    model_obj: &PyObject,
) -> PyResult<Box<dyn survey_sim::lightcurve::LightcurveModel>> {
    if let Ok(kn_model) = model_obj.extract::<PyRef<PyMetzgerKNModel>>(py) {
        Ok(Box::new(kn_model.to_model()))
    } else if let Ok(bw_model) = model_obj.extract::<PyRef<PyBlastwaveModel>>(py) {
        Ok(Box::new(bw_model.to_model()))
    } else if let Ok(param_model) = model_obj.extract::<PyRef<PyParametricModel>>(py) {
        Ok(Box::new(param_model.to_model()))
    } else {
        Ok(Box::new(PythonCallbackModel::new(model_obj.clone_ref(py))))
    }
}

struct PreparedInputs {
    rust_populations: Vec<Box<dyn survey_sim::population::PopulationGenerator>>,
    pop_abs_mag_tables: Vec<Option<(f64, Vec<f64>)>>,
    rust_models: HashMap<String, Box<dyn survey_sim::lightcurve::LightcurveModel>>,
    pad_days: f64,
}

impl PySimulationPipeline {
    fn prepare_inputs(&self, py: Python<'_>, mjd_min: f64, mjd_max: f64) -> PyResult<PreparedInputs> {
        if let Some(ref labels) = self.population_labels {
            if labels.len() != self.populations.len() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "population_labels length ({}) must match populations length ({})",
                    labels.len(),
                    self.populations.len()
                )));
            }
        }

        let mut rust_populations: Vec<Box<dyn survey_sim::population::PopulationGenerator>> =
            Vec::new();
        let mut pop_abs_mag_tables: Vec<Option<(f64, Vec<f64>)>> = Vec::with_capacity(self.populations.len());
        let mut label_counts_init: HashMap<String, usize> = HashMap::new();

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

            let base_gen = extract_population_generator(py, &pop_obj, mjd_min, mjd_max)?;
            let type_name = base_gen.transient_type().to_string();
            let base_label = explicit_label.clone().unwrap_or_else(|| type_name.clone());
            let cnt = label_counts_init.entry(base_label.clone()).or_insert(0);
            *cnt += 1;
            let pop_label = if *cnt == 1 {
                base_label.clone()
            } else {
                format!("{}_{}", base_label, *cnt)
            };

            let mut mag_table: Option<(f64, Vec<f64>)> = None;
            if let Ok(bu_fixed) = pop_obj.extract::<PyRef<PyFixedBu2026KilonovaPopulation>>(py) {
                if let Some(model_obj) = self
                    .models
                    .get(&pop_label)
                    .or_else(|| self.models.get(&base_label))
                    .or_else(|| self.models.get(&type_name))
                {
                    if let Ok(table_fn) = model_obj.getattr(py, "min_abs_mag_table") {
                        let d = PyDict::new(py);
                        let _ = d.set_item("log10_mej_dyn", bu_fixed.log10_mej_dyn);
                        let _ = d.set_item("v_ej_dyn", bu_fixed.v_ej_dyn);
                        let _ = d.set_item("Ye_dyn", bu_fixed.ye_dyn);
                        let _ = d.set_item("log10_mej_wind", bu_fixed.log10_mej_wind);
                        let _ = d.set_item("v_ej_wind", bu_fixed.v_ej_wind);
                        let _ = d.set_item("Ye_wind", bu_fixed.ye_wind);
                        let _ = d.set_item("inclination_EM", bu_fixed.inclination_em);
                        if let Ok(res_obj) = table_fn.call1(py, (d, bu_fixed.vary_inclination, bu_fixed.z_max)) {
                            if let Ok(Some(tbl)) = res_obj.extract::<Option<(f64, Vec<f64>)>>(py) {
                                mag_table = Some(tbl);
                            }
                        }
                    }
                }
            }
            pop_abs_mag_tables.push(mag_table);

            if let Some(lbl) = explicit_label {
                rust_populations.push(Box::new(
                    survey_sim::population::TransientPopulation::new(&lbl, base_gen),
                ));
            } else {
                rust_populations.push(base_gen);
            }
        }

        let mut rust_models = HashMap::with_capacity(self.models.len());
        for (name, model_obj) in &self.models {
            rust_models.insert(name.clone(), extract_lightcurve_model(py, model_obj)?);
        }

        Ok(PreparedInputs {
            rust_populations,
            pop_abs_mag_tables,
            rust_models,
            pad_days: self.pre_survey_padding_days.max(0.0),
        })
    }

    fn execute_multi(
        &self,
        py: Python<'_>,
        criteria_list: &[DetectionCriteria],
        include_undetected: bool,
    ) -> PyResult<Vec<PySimulationResult>> {
        let (mjd_min, mjd_max, survey_duration_years) = {
            let survey_ref = self.survey.borrow(py);
            let pad_days = self.pre_survey_padding_days.max(0.0);
            (
                survey_ref.inner.mjd_min - pad_days,
                survey_ref.inner.mjd_max,
                survey_ref.inner.duration_years,
            )
        };
        let inputs = self.prepare_inputs(py, mjd_min, mjd_max)?;
        let survey_ref = self.survey.borrow(py);
        let survey = &survey_ref.inner;
        let stack_windows_s = self.stack_windows_s.clone();
        let time_window_days = self.time_window_days;
        let skymap_ref = self.skymap.as_ref().map(|s| s.borrow(py));
        let skymap = skymap_ref.as_ref().map(|s| &s.inner);
        let trigger_mjd = self.trigger_mjd;
        let results = py.allow_threads(|| {
            run_pipeline_multi_borrowed(
                survey,
                &inputs.rust_populations,
                &inputs.pop_abs_mag_tables,
                &inputs.rust_models,
                criteria_list,
                self.n_transients,
                self.seed,
                stack_windows_s,
                time_window_days,
                include_undetected,
                skymap,
                trigger_mjd,
                inputs.pad_days,
            )
        });
        Ok(results
            .into_iter()
            .map(|r| pipeline_result_to_py(r, survey_duration_years))
            .collect())
    }
}

fn pipeline_result_to_py(result: PipelineResult, survey_duration_years: f64) -> PySimulationResult {
    let per_type_extras = result.per_type_extras;
    PySimulationResult {
        n_simulated: result.n_simulated,
        n_detected: result.n_detected,
        n_undetected: result.n_undetected,
        rate_summaries: result
            .rate_summaries
            .iter()
            .enumerate()
            .map(|(i, rs)| {
                let (n_sim, n_det, eff_vt) = per_type_extras.get(i).copied().unwrap_or((0, 0, 0.0));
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
    }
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
        let criteria = self.detection.borrow(py).inner.clone();
        Ok(self.execute_multi(py, &[criteria], include_undetected)?.pop().unwrap())
    }

    /// Evaluate multiple `DetectionCriteria` in a single shared Phase 0/1/2 pass (0-ULP identical
    /// to calling `run()` separately per regime). Accepts `dict[str, DetectionCriteria]` or `list`.
    #[pyo3(signature = (criteria, include_undetected = false))]
    fn run_multi(
        &self,
        py: Python<'_>,
        criteria: &Bound<'_, PyAny>,
        include_undetected: bool,
    ) -> PyResult<PyObject> {
        if let Ok(dict) = criteria.downcast::<PyDict>() {
            let mut keys: Vec<PyObject> = Vec::with_capacity(dict.len());
            let mut crits: Vec<DetectionCriteria> = Vec::with_capacity(dict.len());
            for (k, v) in dict.iter() {
                let c: PyRef<'_, PyDetectionCriteria> = v.extract()?;
                keys.push(k.into_pyobject(py)?.into());
                crits.push(c.inner.clone());
            }
            if crits.is_empty() || crits.len() > 128 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "run_multi requires between 1 and 128 DetectionCriteria regimes",
                ));
            }
            let out_results = self.execute_multi(py, &crits, include_undetected)?;
            let out_dict = PyDict::new(py);
            for (k, res) in keys.into_iter().zip(out_results.into_iter()) {
                out_dict.set_item(k, res.into_pyobject(py)?)?;
            }
            Ok(out_dict.into())
        } else {
            let items: Vec<PyRef<'_, PyDetectionCriteria>> = criteria.extract()?;
            if items.is_empty() || items.len() > 128 {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "run_multi requires between 1 and 128 DetectionCriteria regimes",
                ));
            }
            let crits: Vec<DetectionCriteria> = items.iter().map(|c| c.inner.clone()).collect();
            let out_results = self.execute_multi(py, &crits, include_undetected)?;
            let py_list = pyo3::types::PyList::new(
                py,
                out_results
                    .into_iter()
                    .map(|r| r.into_pyobject(py))
                    .collect::<PyResult<Vec<_>>>()?,
            )?;
            Ok(py_list.into())
        }
    }
}

fn lookup_abs_mag_table(table: &(f64, Vec<f64>), z: f64) -> Option<f64> {
    let (z_hi, ref bins) = *table;
    if bins.is_empty() || z < 0.0 || z > z_hi || !z.is_finite() {
        return None;
    }
    let idx = ((z / z_hi) * bins.len() as f64).floor() as usize;
    Some(bins[idx.min(bins.len() - 1)])
}

#[derive(Default)]
struct RegimeAcc {
    total_simulated: usize,
    total_detected: usize,
    total_undetected: usize,
    rate_summaries: Vec<survey_sim::efficiency::rates::RateSummary>,
    per_type_extras: Vec<(usize, usize, f64)>,
    efficiency_grids: HashMap<String, Vec<(f64, f64)>>,
    detected_sources: Vec<DetectedSourceData>,
    undetected_sources: Vec<DetectedSourceData>,
}

impl From<RegimeAcc> for PipelineResult {
    fn from(r: RegimeAcc) -> Self {
        Self {
            n_simulated: r.total_simulated,
            n_detected: r.total_detected,
            n_undetected: r.total_undetected,
            rate_summaries: r.rate_summaries,
            per_type_extras: r.per_type_extras,
            efficiency_grids: r.efficiency_grids,
            detected_sources: r.detected_sources,
            undetected_sources: r.undetected_sources,
        }
    }
}

fn align_eval_to_obs(
    survey: &survey_sim::survey::SurveyStore,
    inst: &survey_sim::types::TransientInstance,
    obs_indices: &[usize],
    mut eval: survey_sim::lightcurve::LightcurveEvaluation,
    post_only_eval: bool,
) -> survey_sim::lightcurve::LightcurveEvaluation {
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
}

#[allow(clippy::too_many_arguments)]
fn eval_non_batch_item<'a>(
    item: &'a (usize, Vec<usize>, u128),
    instances: &[survey_sim::types::TransientInstance],
    survey: &survey_sim::survey::SurveyStore,
    model: &dyn survey_sim::lightcurve::LightcurveModel,
    all_post_only: bool,
    filter_mask2: &(impl Fn(usize, &[usize], u128) -> u128 + Sync),
) -> Option<(
    usize,
    &'a Vec<usize>,
    u128,
    survey_sim::lightcurve::LightcurveEvaluation,
)> {
    let (local_idx, obs_indices, mask1) = item;
    let mask2 = filter_mask2(*local_idx, obs_indices, *mask1);
    if mask2 == 0 {
        return None;
    }
    let inst = &instances[*local_idx];
    let mut times = Vec::with_capacity(obs_indices.len());
    let mut bands = Vec::with_capacity(obs_indices.len());
    for &oi in obs_indices {
        let obs = survey.get(oi);
        if !(all_post_only && obs.mjd < inst.t_exp) {
            times.push(obs.mjd);
            bands.push(obs.band.clone());
        }
    }
    if times.is_empty() {
        return Some((
            *local_idx,
            obs_indices,
            mask2,
            survey_sim::lightcurve::LightcurveEvaluation {
                apparent_mags: HashMap::new(),
                times_mjd: Vec::new(),
            },
        ));
    }
    model
        .evaluate(inst, &times, &bands)
        .ok()
        .map(|ev| (*local_idx, obs_indices, mask2, ev))
}

/// Shared multi-regime / outer-chunked pipeline runner (`0`-ULP identical to separate `run()` calls).
fn run_pipeline_multi_borrowed(
    survey: &survey_sim::survey::SurveyStore,
    populations: &[Box<dyn survey_sim::population::PopulationGenerator>],
    pop_abs_mag_tables: &[Option<(f64, Vec<f64>)>],
    models: &HashMap<String, Box<dyn survey_sim::lightcurve::LightcurveModel>>,
    criteria_list: &[DetectionCriteria],
    n_transients: usize,
    seed: u64,
    stack_windows_s: Option<Vec<f64>>,
    time_window_days: Option<f64>,
    include_undetected: bool,
    skymap: Option<&survey_sim::skymap::Skymap>,
    trigger_mjd: Option<f64>,
    pre_survey_padding_days: f64,
) -> Vec<PipelineResult> {
    use rand::SeedableRng;
    use rayon::prelude::*;
    use std::time::Instant;

    const OUTER_CHUNK_SIZE: usize = 65_536;
    const OUTER_MIN_TAIL: usize = 8_192;
    const EVAL_CHUNK_SIZE: usize = 16_384;
    const N_Z_BINS: usize = 20;

    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    let cosmo = survey_sim::types::Cosmology::default();
    let n_reg = criteria_list.len();

    let eff_criteria: Vec<DetectionCriteria> = criteria_list
        .iter()
        .map(|c| {
            let mut ec = c.clone();
            if let Some(ref ws) = stack_windows_s {
                if ec.stack_windows_s.is_empty() {
                    ec.stack_windows_s = ws.clone();
                }
            }
            ec
        })
        .collect();

    let pad_days = pre_survey_padding_days.max(0.0);
    let injection_duration_years = if survey.duration_years > 0.0 || pad_days > 0.0 {
        ((survey.mjd_max - (survey.mjd_min - pad_days)) / 365.25).max(0.0)
    } else {
        0.0
    };

    let all_post_only = eff_criteria.iter().all(|c| c.stack_windows_s.is_empty());
    let min_gal_all = eff_criteria
        .iter()
        .map(|c| c.min_galactic_lat.max(0.0))
        .fold(f64::INFINITY, f64::min);
    let skip_low_b_all = !include_undetected && min_gal_all > 0.0;
    let survey_omega_sr = estimate_survey_omega(survey.n_pixels(), survey.nside());
    let omega_full_sky = 4.0 * std::f64::consts::PI;

    let mut accs: Vec<RegimeAcc> = (0..n_reg).map(|_| RegimeAcc::default()).collect();
    let mut label_counts: HashMap<String, usize> = HashMap::new();

    for (pop_idx, pop) in populations.iter().enumerate() {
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

        let model_opt = models
            .get(&pop_label)
            .or_else(|| models.get(&base_label))
            .or_else(|| models.get(&type_name));

        let use_unbinned_vt =
            skymap.is_none() && n_transients > 0 && pop.unbinned_vt_weight(0.0, &cosmo).is_some();
        let can_outer_stream = skymap.is_none()
            && trigger_mjd.is_none()
            && use_unbinned_vt
            && pop.z_max() > 0.0
            && n_transients > 73_728;

        let outer_ranges: Vec<(usize, usize)> = if !can_outer_stream {
            vec![(0, n_transients)]
        } else {
            let mut ranges = Vec::new();
            let mut start = 0usize;
            while start < n_transients {
                let mut end = (start + OUTER_CHUNK_SIZE).min(n_transients);
                if n_transients > end && (n_transients - end) < OUTER_MIN_TAIL {
                    end = n_transients;
                }
                ranges.push((start, end));
                start = end;
            }
            ranges
        };

        let pop_type = pop.transient_type();
        let pop_table = pop_abs_mag_tables.get(pop_idx).and_then(|t| t.as_ref());

        let mut total_matched = 0usize;
        let mut n_evaluations = 0usize;
        let mut phase1_secs = 0.0_f64;
        let mut phase2_secs = 0.0_f64;
        let mut phase3_secs = 0.0_f64;
        let mut n_detected_pop = vec![0usize; n_reg];
        let mut sum_v_weights_pop = vec![0.0_f64; n_reg];
        let mut pop_z_max = pop.z_max();
        let mut grids_pop: Option<Vec<EfficiencyGrid>> = if can_outer_stream {
            let z_axis_max = (pop_z_max * 1.05).max(1e-6);
            Some(
                (0..n_reg)
                    .map(|_| EfficiencyGrid::new(vec![GridAxis::uniform("z", 0.0, z_axis_max, N_Z_BINS)]))
                    .collect(),
            )
        } else {
            None
        };

        for &(outer_start, outer_end) in &outer_ranges {
            let chunk_n = outer_end - outer_start;
            let mut instances = pop.generate(chunk_n, &mut rng);
            if let Some(map) = skymap {
                map.place_instances(&mut instances, &cosmo, &mut rng);
            }
            if let Some(t_exp) = trigger_mjd {
                instances.iter_mut().for_each(|inst| inst.t_exp = t_exp);
            }
            if grids_pop.is_none() {
                let actual_z_max = instances.iter().map(|i| i.z).fold(0.0f64, f64::max);
                pop_z_max = pop.z_max().max(actual_z_max);
                let z_axis_max = (pop_z_max * 1.05).max(1e-6);
                grids_pop = Some(
                    (0..n_reg)
                        .map(|_| {
                            EfficiencyGrid::new(vec![GridAxis::uniform("z", 0.0, z_axis_max, N_Z_BINS)])
                        })
                        .collect(),
                );
            }
            let Some(model) = model_opt else {
                continue;
            };
            let default_window =
                time_window_days.unwrap_or_else(|| model.max_phase_days_for_type(pop_type));

            let t_phase1 = Instant::now();
            let matched: Vec<(usize, Vec<usize>)> = instances
                .par_iter()
                .enumerate()
                .filter_map(|(i, inst)| {
                    if skip_low_b_all && inst.coord.galactic_lat().abs() < min_gal_all {
                        return None;
                    }
                    let time_window = if time_window_days.is_some() {
                        default_window
                    } else {
                        model.max_phase_days_for_instance(inst)
                    };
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
            phase1_secs += t_phase1.elapsed().as_secs_f64();
            total_matched += matched.len();

            // Filter 1 per candidate -> bitmask across active criteria regimes.
            let surviving_matched: Vec<(usize, Vec<usize>, u128)> = matched
                .into_par_iter()
                .filter_map(|(local_idx, obs_indices)| {
                    if include_undetected {
                        let full_mask = if n_reg == 128 { u128::MAX } else { (1u128 << n_reg) - 1 };
                        return Some((local_idx, obs_indices, full_mask));
                    }
                    let inst = &instances[local_idx];
                    let gal_abs = inst.coord.galactic_lat().abs();
                    let mut mask1 = 0u128;
                    for (k, crit) in eff_criteria.iter().enumerate() {
                        if (crit.min_galactic_lat <= 0.0 || gal_abs >= crit.min_galactic_lat)
                            && survey_sim::detection::is_potentially_detectable_with_window(
                                inst,
                                &obs_indices,
                                survey,
                                crit,
                                Some(model.as_ref()),
                                time_window_days,
                            )
                        {
                            mask1 |= 1u128 << k;
                        }
                    }
                    if mask1 == 0 {
                        None
                    } else {
                        Some((local_idx, obs_indices, mask1))
                    }
                })
                .collect();

            let mut local_det_flags = vec![vec![false; chunk_n]; n_reg];
            let build_eval_inputs = |inst: &survey_sim::types::TransientInstance,
                                     obs_indices: &[usize],
                                     post_only: bool|
             -> (Vec<f64>, Vec<survey_sim::types::Band>) {
                let mut times = Vec::with_capacity(obs_indices.len());
                let mut bands = Vec::with_capacity(obs_indices.len());
                for &oi in obs_indices {
                    let obs = survey.get(oi);
                    if post_only && obs.mjd < inst.t_exp {
                        continue;
                    }
                    times.push(obs.mjd);
                    bands.push(obs.band.clone());
                }
                (times, bands)
            };

            for chunk in surviving_matched.chunks(EVAL_CHUNK_SIZE) {
                let t_c2 = Instant::now();
                let mut unpruned_k = vec![0usize; n_reg];
                let mut eval_items: Vec<(
                    usize,
                    &Vec<usize>,
                    u128,
                    Vec<f64>,
                    Vec<survey_sim::types::Band>,
                )> = Vec::new();
                let mut empty_evals: Vec<(
                    usize,
                    &Vec<usize>,
                    u128,
                    survey_sim::lightcurve::LightcurveEvaluation,
                )> = Vec::new();

                if model.supports_batch() {
                    for (local_idx, obs_indices, mask1) in chunk {
                        let inst = &instances[*local_idx];
                        let has_post = obs_indices.iter().any(|&oi| survey.get(oi).mjd >= inst.t_exp);
                        for (k, crit) in eff_criteria.iter().enumerate() {
                            if (mask1 & (1u128 << k)) != 0
                                && (!crit.stack_windows_s.is_empty() || has_post)
                            {
                                unpruned_k[k] += 1;
                            }
                        }
                        let (times, bands) = build_eval_inputs(inst, obs_indices, all_post_only);
                        if times.is_empty() {
                            empty_evals.push((
                                *local_idx,
                                obs_indices,
                                *mask1,
                                survey_sim::lightcurve::LightcurveEvaluation {
                                    apparent_mags: HashMap::new(),
                                    times_mjd: Vec::new(),
                                },
                            ));
                        } else {
                            eval_items.push((*local_idx, obs_indices, *mask1, times, bands));
                        }
                    }
                }

                let mut allow_f2 = vec![false; n_reg];
                for (k, crit) in eff_criteria.iter().enumerate() {
                    if !include_undetected && crit.stack_windows_s.is_empty() {
                        allow_f2[k] = !model.supports_batch() || can_outer_stream || unpruned_k[k] >= 65;
                    }
                }
                let filter_mask2 = |local_idx: usize, obs_indices: &[usize], mask1: u128| -> u128 {
                    let needs_check = (0..n_reg)
                        .any(|k| allow_f2[k] && (mask1 & (1u128 << k)) != 0);
                    if !needs_check {
                        return mask1;
                    }
                    let inst = &instances[local_idx];
                    let lb_opt = pop_table
                        .and_then(|t| lookup_abs_mag_table(t, inst.z))
                        .or_else(|| model.strict_abs_mag_lower_bound(inst));
                    let Some(lb) = lb_opt else {
                        return mask1;
                    };
                    let sample_seed =
                        survey_sim::detection::instance_noise_seed(seed, pop_idx, outer_start + local_idx);
                    let mut mask2 = 0u128;
                    for (k, crit) in eff_criteria.iter().enumerate() {
                        if (mask1 & (1u128 << k)) == 0 {
                            continue;
                        }
                        if !allow_f2[k]
                            || survey_sim::detection::is_detectable_for_noise_seed(
                                inst, obs_indices, survey, crit, lb, sample_seed,
                            )
                        {
                            mask2 |= 1u128 << k;
                        }
                    }
                    mask2
                };

                let mut small_evals: HashMap<usize, HashMap<usize, survey_sim::lightcurve::LightcurveEvaluation>> =
                    HashMap::new();

                let evaluations: Vec<(
                    usize,
                    &Vec<usize>,
                    u128,
                    survey_sim::lightcurve::LightcurveEvaluation,
                )> = if model.supports_batch() {
                    let unpruned_union = eval_items.len();
                    let min_bucket = if can_outer_stream || unpruned_union >= 65 {
                        256
                    } else {
                        64
                    };
                    let eval_items: Vec<_> = eval_items
                        .into_par_iter()
                        .filter_map(|(local_idx, obs_indices, mask1, times, bands)| {
                            let m2 = filter_mask2(local_idx, obs_indices, mask1);
                            if m2 == 0 {
                                None
                            } else {
                                Some((local_idx, obs_indices, m2, times, bands))
                            }
                        })
                        .collect();

                    if n_reg > 1 && !can_outer_stream && min_bucket == 256 {
                        for k in 0..n_reg {
                            if unpruned_k[k] >= 1 && unpruned_k[k] <= 64 {
                                let sub: Vec<_> = eval_items
                                    .iter()
                                    .filter(|(_, _, m2, _, _)| (m2 & (1u128 << k)) != 0)
                                    .collect();
                                if !sub.is_empty() {
                                    let b_insts: Vec<_> =
                                        sub.iter().map(|(i, _, _, _, _)| &instances[*i]).collect();
                                    let b_times: Vec<_> =
                                        sub.iter().map(|(_, _, _, t, _)| t.as_slice()).collect();
                                    let b_bands: Vec<_> =
                                        sub.iter().map(|(_, _, _, _, b)| b.as_slice()).collect();
                                    let sub_res = model.batch_evaluate_with_min_bucket(
                                        &b_insts, &b_times, &b_bands, 64,
                                    );
                                    let mut map_k = HashMap::with_capacity(sub.len());
                                    for ((local_idx, _, _, _, _), res) in sub.into_iter().zip(sub_res) {
                                        if let Ok(ev) = res {
                                            map_k.insert(*local_idx, ev);
                                        }
                                    }
                                    small_evals.insert(k, map_k);
                                }
                            }
                        }
                    }

                    let batch_instances: Vec<_> =
                        eval_items.iter().map(|(i, _, _, _, _)| &instances[*i]).collect();
                    let times_refs: Vec<_> =
                        eval_items.iter().map(|(_, _, _, t, _)| t.as_slice()).collect();
                    let bands_refs: Vec<_> =
                        eval_items.iter().map(|(_, _, _, _, b)| b.as_slice()).collect();
                    let results = if batch_instances.is_empty() {
                        Vec::new()
                    } else {
                        model.batch_evaluate_with_min_bucket(
                            &batch_instances,
                            &times_refs,
                            &bands_refs,
                            min_bucket,
                        )
                    };
                    let mut out = Vec::with_capacity(eval_items.len() + empty_evals.len());
                    for ((local_idx, obs_indices, mask2, _, _), res) in
                        eval_items.into_iter().zip(results.into_iter())
                    {
                        if let Ok(ev) = res {
                            out.push((local_idx, obs_indices, mask2, ev));
                        }
                    }
                    if !empty_evals.is_empty() {
                        out.extend(empty_evals);
                        out.sort_by_key(|(local_idx, _, _, _)| *local_idx);
                    }
                    out
                } else if model.requires_gil() {
                    chunk
                        .iter()
                        .filter_map(|item| {
                            eval_non_batch_item(
                                item,
                                &instances,
                                survey,
                                model.as_ref(),
                                all_post_only,
                                &filter_mask2,
                            )
                        })
                        .collect()
                } else {
                    chunk
                        .par_iter()
                        .filter_map(|item| {
                            eval_non_batch_item(
                                item,
                                &instances,
                                survey,
                                model.as_ref(),
                                all_post_only,
                                &filter_mask2,
                            )
                        })
                        .collect()
                };
                phase2_secs += t_c2.elapsed().as_secs_f64();
                n_evaluations += evaluations.len();

                let t_c3 = Instant::now();
                let detection_results: Vec<(
                    usize,
                    Vec<(
                        usize,
                        survey_sim::detection::DetectionResult,
                        Vec<survey_sim::detection::PhotometryMeasurement>,
                        Vec<(f64, f64, String)>,
                    )>,
                )> = evaluations
                    .into_par_iter()
                    .map(|(local_idx, obs_indices, mask2, eval)| {
                        let inst = &instances[local_idx];
                        let aligned_eval =
                            align_eval_to_obs(survey, inst, obs_indices, eval, all_post_only);
                        let obs_refs: Vec<&survey_sim::survey::SurveyObservation> =
                            obs_indices.iter().map(|&oi| survey.get(oi)).collect();
                        let depths: Vec<f64> = obs_indices
                            .iter()
                            .map(|&oi| survey.depth_at(oi, &inst.coord))
                            .collect();
                        let sample_seed = survey_sim::detection::instance_noise_seed(
                            seed,
                            pop_idx,
                            outer_start + local_idx,
                        );
                        let mut per_reg = Vec::new();
                        for (k, crit) in eff_criteria.iter().enumerate() {
                            if (mask2 & (1u128 << k)) == 0 {
                                continue;
                            }
                            let ev_ref = small_evals
                                .get(&k)
                                .and_then(|m| m.get(&local_idx));
                            let mut result_phot = survey_sim::detection::evaluate_detection_pipeline(
                                ev_ref.unwrap_or(&aligned_eval),
                                &obs_refs,
                                Some(&depths),
                                crit,
                                Some(inst.t_exp),
                                Some(sample_seed),
                                include_undetected,
                                false,
                            );
                            survey_sim::detection::apply_post_detection_cuts(
                                &mut result_phot.0,
                                &inst.coord,
                                crit,
                                sample_seed,
                            );
                            per_reg.push((k, result_phot.0, result_phot.1, result_phot.2));
                        }
                        (local_idx, per_reg)
                    })
                    .collect();
                phase3_secs += t_c3.elapsed().as_secs_f64();

                for (local_idx, per_reg) in detection_results {
                    let inst = &instances[local_idx];
                    for (k, result, phot, non_detections) in per_reg {
                        if result.detected {
                            local_det_flags[k][local_idx] = true;
                            n_detected_pop[k] += 1;
                            if use_unbinned_vt {
                                if let Some(w) = pop.unbinned_vt_weight(inst.z, &cosmo) {
                                    sum_v_weights_pop[k] += w;
                                }
                            }
                            let photometry: Vec<(f64, f64, f64, f64, String)> = phot
                                .into_iter()
                                .filter(|p| p.is_detected)
                                .map(|p| (p.mjd, p.observed_mag, p.mag_err, p.model_mag, p.band))
                                .collect();
                            if !photometry.is_empty() {
                                accs[k].detected_sources.push(DetectedSourceData::from_instance(
                                    inst, &pop_label, photometry, non_detections,
                                ));
                            }
                        } else if include_undetected {
                            let photometry: Vec<(f64, f64, f64, f64, String)> = phot
                                .into_iter()
                                .map(|p| (p.mjd, p.observed_mag, p.mag_err, p.model_mag, p.band))
                                .collect();
                            if !photometry.is_empty() || !non_detections.is_empty() {
                                accs[k].undetected_sources.push(DetectedSourceData::from_instance(
                                    inst, &pop_label, photometry, non_detections,
                                ));
                                accs[k].total_undetected += 1;
                            }
                        }
                    }
                }
            }

            if let Some(ref mut grids) = grids_pop {
                for (k, grid) in grids.iter_mut().enumerate() {
                    for (local_idx, inst) in instances.iter().enumerate() {
                        grid.record_1d(inst.z, local_det_flags[k][local_idx]);
                    }
                }
            }
        }

        if model_opt.is_none() {
            continue;
        }

        eprintln!(
            "[pipeline] Phase 1 spatial match: {:.1}s, {} matched of {} generated",
            phase1_secs, total_matched, n_transients
        );
        eprintln!(
            "[pipeline] Phase 2 lightcurve eval: {:.1}s, {} evaluations",
            phase2_secs, n_evaluations
        );
        eprintln!("[pipeline] Phase 3 detection: {:.1}s", phase3_secs);

        let grids = grids_pop.unwrap();
        for (k, grid) in grids.into_iter().enumerate() {
            let n_det = n_detected_pop[k];
            let overall_eff = n_det as f64 / n_transients.max(1) as f64;
            let eff_vs_z = grid.marginalize_over("z").unwrap_or_default();
            accs[k].efficiency_grids.insert(pop_label.clone(), eff_vs_z.clone());

            let effective_vt_gpc3_yr = if skymap.is_some() {
                0.0
            } else if use_unbinned_vt {
                injection_duration_years * sum_v_weights_pop[k] / n_transients as f64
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

            accs[k].rate_summaries.push(survey_sim::efficiency::rates::RateSummary {
                transient_type: pop_label.clone(),
                volumetric_rate: pop.volumetric_rate(),
                detections_per_year,
                detections_total,
                overall_efficiency: overall_eff,
                survey_omega_sr,
                z_max: pop_z_max,
                recovery: None,
            });
            accs[k].per_type_extras.push((n_transients, n_det, effective_vt_gpc3_yr));
            accs[k].total_simulated += n_transients;
            accs[k].total_detected += n_det;
        }
    }

    accs.into_iter().map(PipelineResult::from).collect()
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

impl DetectedSourceData {
    fn from_instance(
        inst: &survey_sim::types::TransientInstance,
        pop_label: &str,
        photometry: Vec<(f64, f64, f64, f64, String)>,
        non_detections: Vec<(f64, f64, String)>,
    ) -> Self {
        Self {
            true_params: inst.model_params.clone(),
            z: inst.z,
            ra: inst.coord.ra,
            dec: inst.coord.dec,
            mw_extinction_av: inst.mw_extinction_av,
            host_extinction_av: inst.host_extinction_av,
            peak_abs_mag: inst.peak_abs_mag,
            t_exp: inst.t_exp,
            transient_type: pop_label.to_string(),
            photometry,
            non_detections,
        }
    }
}

/// Simulated detected (or saved undetected) transient with photometry and injected truth.
#[pyclass]
#[pyo3(name = "DetectedSource")]
#[derive(Clone)]
pub struct PyDetectedSource {
    data: DetectedSourceData,
}

#[pymethods]
impl PyDetectedSource {
    /// True injected model parameters dict.
    #[getter]
    fn true_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.data.true_params {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    /// True cosmological redshift z.
    #[getter]
    fn z(&self) -> f64 { self.data.z }

    /// Injected right ascension in degrees (ICRS).
    #[getter]
    fn ra(&self) -> f64 { self.data.ra }

    /// Injected declination in degrees (ICRS).
    #[getter]
    fn dec(&self) -> f64 { self.data.dec }

    /// Milky Way dust extinction A_V in magnitudes (Planck Collaboration XI 2014).
    #[getter]
    fn mw_extinction_av(&self) -> f64 { self.data.mw_extinction_av }

    /// Host-galaxy rest-frame dust extinction A_V in magnitudes (CCM89, R_V=3.1).
    #[getter]
    fn host_extinction_av(&self) -> f64 { self.data.host_extinction_av }

    /// Injected peak absolute magnitude (AB).
    #[getter]
    fn peak_abs_mag(&self) -> f64 { self.data.peak_abs_mag }

    /// True explosion/merger epoch in MJD.
    #[getter]
    fn t_exp(&self) -> f64 { self.data.t_exp }

    /// Population label or transient class name (e.g. ``"Kilonova"``, ``"SNIa"``).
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

/// Aggregated outputs from a completed ``SimulationPipeline.run()`` or ``run_multi()``.
#[pyclass]
#[pyo3(name = "SimulationResult")]
pub struct PySimulationResult {
    /// Total Monte Carlo transients generated across all populations.
    #[pyo3(get)]
    pub n_simulated: usize,
    /// Total transients passing all detection criteria across all populations.
    #[pyo3(get)]
    pub n_detected: usize,
    /// Total undetected transients recorded (only populated when ``include_undetected=True``).
    #[pyo3(get)]
    pub n_undetected: usize,
    /// Per-population rate, efficiency, and sensitive spacetime volume ``<VT>`` summaries.
    #[pyo3(get)]
    pub rate_summaries: Vec<PyRateSummary>,
    /// Per-population 1D redshift efficiency curves mapping label -> list of ``(z_mid, eff)``.
    #[pyo3(get)]
    pub efficiency_grids: HashMap<String, Vec<(f64, f64)>>,
    pub detected_sources: Vec<PyDetectedSource>,
    /// Undetected sources with synthetic photometry/limits (when ``include_undetected=True``).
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

/// Per-population volumetric rate forecast and sensitive spacetime volume ``<VT>`` summary.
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
/// Result of ``RateSummary.upper_limit(confidence_level, n_observed)``. Uses the
/// exact Garwood (1936, https://doi.org/10.2307/2333958) / Gehrels (1986, ApJ 303, 336)
/// one-sided Poisson confidence bound; for ``n_observed = 0``,
/// ``rate_upper = -ln(1 - CL) / VT_eff`` (e.g. ``2.996 / VT_eff`` at 95% CL).
#[pyclass]
#[pyo3(name = "RateUpperLimit")]
#[derive(Clone)]
pub struct PyRateUpperLimit {
    /// Transient class or population label.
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
    /// Effective survey duration in years.
    #[pyo3(get)]
    pub survey_duration_years: f64,
    /// Estimated survey footprint solid angle in steradians.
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

/// Results from a Target-of-Opportunity (ToO) GW follow-up simulation (``run_too_simulation``).
#[pyclass]
#[pyo3(name = "TooSimulationResult")]
pub struct PyTooSimulationResult {
    /// Built-in ToO strategy identifier (e.g. ``"rubin_gold"``, ``"ztf"``).
    #[pyo3(get)]
    pub strategy_name: String,
    /// Total number of simulated GW events evaluated.
    #[pyo3(get)]
    pub n_events: usize,
    /// Number of GW events whose counterpart was detected.
    #[pyo3(get)]
    pub n_detected: usize,
    /// Overall electromagnetic counterpart recovery fraction ``n_detected / n_events``.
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
    let rust_pop = extract_population_generator(py, &population, mjd_min, mjd_max)?;

    let rust_model = extract_lightcurve_model(py, &model)?;

    let criteria = detection.inner.clone();

    // Release the GIL across Rayon Phase 1/3; PythonCallbackModel re-acquires the GIL during Phase 2.
    let result = py.allow_threads(|| {
        survey_sim::pipeline::too::run_too_simulation(
            &gw_events,
            too_strategy.as_ref(),
            rust_pop.as_ref(),
            rust_model.as_ref(),
            &criteria,
            trigger_mjd,
            include_bbh,
        )
    });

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
