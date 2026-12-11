use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use survey_sim::lightcurve::blastwave_model::BlastwaveModel;
use survey_sim::lightcurve::cosmology::{extinction_in_band, host_extinction_in_band};
use survey_sim::lightcurve::python_model::python_result_to_evaluation;
use survey_sim::lightcurve::{LightcurveEvaluation, LightcurveModel, LightcurveError};
use survey_sim::lightcurve::parametric::{parse_svi_model_name, ParametricModel};
use survey_sim::types::{Band, SkyCoord, TransientInstance, TransientType};

/// Native Rust 300-shell 1-zone Metzger kilonova model (Metzger 2017, LRR 20, 3).
///
/// Solves radioactive r-process heating, expansion cooling, and the receding tau=1
/// photosphere across 300 velocity shells in parallel without Python GIL overhead
/// (https://ui.adsabs.harvard.edu/abs/2017LRR....20....3M/abstract).
///
/// Parameters
/// ----------
/// peak_abs_mag : float, default -16.0
///     Reference peak absolute magnitude (used only when evaluating fallback templates).
/// max_phase_days : float, default 25.0
///     Maximum rest-frame days past merger evaluated before clamping to 99.0 mag.
#[pyclass]
#[pyo3(name = "MetzgerKNModel")]
pub struct PyMetzgerKNModel {
    pub(crate) peak_abs_mag: f64,
    pub(crate) max_phase_days: f64,
}

#[pymethods]
impl PyMetzgerKNModel {
    #[new]
    #[pyo3(signature = (peak_abs_mag=-16.0, max_phase_days=25.0))]
    fn new(peak_abs_mag: f64, max_phase_days: f64) -> Self {
        Self {
            peak_abs_mag,
            max_phase_days,
        }
    }

    /// Evaluate dust-free absolute AB magnitudes at 10 pc (z = 0) using survey_sim's
    /// internal 300-shell Metzger model (`evaluate_metzger`).
    #[pyo3(signature = (mej, vej, kappa, times_days, bands=None))]
    fn evaluate_abs_mags(
        &self,
        mej: f64,
        vej: f64,
        kappa: f64,
        times_days: Vec<f64>,
        bands: Option<Vec<String>>,
    ) -> PyResult<HashMap<String, Vec<f64>>> {
        let mut params = HashMap::new();
        params.insert("mej".to_string(), mej);
        params.insert("vej".to_string(), vej);
        params.insert("kappa".to_string(), kappa);
        let inst = TransientInstance {
            coord: SkyCoord::new(0.0, 0.0),
            z: 0.0,
            d_l: 1.0e-5, // 10 pc in Mpc -> apparent AB mag equals absolute AB mag
            t_exp: 0.0,
            peak_abs_mag: self.peak_abs_mag,
            transient_type: TransientType::Kilonova,
            model_params: params,
            mw_extinction_av: 0.0,
            host_extinction_av: 0.0,
        };
        let band_names = bands.unwrap_or_else(|| {
            vec!["g".to_string(), "r".to_string(), "i".to_string()]
        });
        let band_objs: Vec<Band> = band_names.iter().map(|b| Band::new(b)).collect();
        let eval = self
            .to_model()
            .evaluate(&inst, &times_days, &band_objs)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(eval.apparent_mags)
    }
}

impl PyMetzgerKNModel {
    pub fn to_model(&self) -> ParametricModel {
        use lightcurve_fitting::SviModelName;
        ParametricModel::new()
            .with_model(SviModelName::MetzgerKN)
            .with_max_phase(self.max_phase_days)
    }
}

/// Generic parametric lightcurve model.
///
/// Uses the built-in parametric models from lightcurve-fitting (TDE, Bazin, Villar, etc.).
/// The model is automatically selected based on the transient type, or can be
/// overridden via the `model_name` parameter.
#[pyclass]
#[pyo3(name = "ParametricModel")]
pub struct PyParametricModel {
    pub(crate) model_override: Option<lightcurve_fitting::SviModelName>,
    pub(crate) max_phase_days: Option<f64>,
    pub(crate) color_offsets: HashMap<String, f64>,
}

#[pymethods]
impl PyParametricModel {
    #[new]
    #[pyo3(signature = (model_name=None, max_phase_days=None, color_offsets=None))]
    fn new(
        model_name: Option<String>,
        max_phase_days: Option<f64>,
        color_offsets: Option<HashMap<String, f64>>,
    ) -> PyResult<Self> {
        let model_override = match model_name {
            Some(ref name) => Some(parse_svi_model_name(name).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown ParametricModel template '{name}'. Expected one of: \
                     bazin, villar, tde, arnett, magnetar, shockcooling, afterglow, metzgerkn"
                ))
            })?),
            None => None,
        };
        Ok(Self {
            model_override,
            max_phase_days,
            color_offsets: color_offsets.unwrap_or_default(),
        })
    }
}

impl PyParametricModel {
    pub fn to_model(&self) -> ParametricModel {
        let mut model = if let Some(svi) = self.model_override {
            ParametricModel::new().with_model(svi)
        } else {
            ParametricModel::new()
        };
        if let Some(mp) = self.max_phase_days {
            model = model.with_max_phase(mp);
        }
        for (band, &offset) in &self.color_offsets {
            model = model.with_color_offset(band, offset);
        }
        model
    }
}

/// Python callback lightcurve model wrapping a Python object with .predict().
///
/// Designed for fiestaEM SurrogateModel integration.
/// If the Python object has a `batch_predict` method, batch evaluation
/// via GPU (e.g., JAX vmap) is automatically enabled.
pub struct PythonCallbackModel {
    callback: PyObject,
    has_batch: bool,
    has_columnar: bool,
    has_min_pad_bucket: bool,
    min_phase_days: f64,
    max_phase_days: f64,
    apply_host_extinction: bool,
}

impl PythonCallbackModel {
    pub fn new(callback: PyObject) -> Self {
        let (has_batch, has_columnar, has_min_pad_bucket, min_phase_days, max_phase_days, apply_host_extinction) =
            Python::with_gil(|py| {
                let batch = callback.getattr(py, "batch_predict").is_ok();
                let batch_fn = callback.getattr(py, "batch_evaluate_arrays");
                let columnar = batch_fn.is_ok();
                let min_bucket_arg = batch_fn
                    .and_then(|f| f.getattr(py, "__code__"))
                    .and_then(|c| c.getattr(py, "co_argcount"))
                    .and_then(|n| n.extract::<usize>(py))
                    .map(|c| c >= 11)
                    .unwrap_or(false);
                let min_phase = callback
                    .getattr(py, "min_phase_days")
                    .and_then(|v| v.extract::<f64>(py))
                    .unwrap_or(0.0);
                let max_phase = callback
                    .getattr(py, "max_phase_days")
                    .and_then(|v| v.extract::<f64>(py))
                    .unwrap_or(30.0);
                let apply_host = callback
                    .getattr(py, "apply_host_extinction")
                    .and_then(|v| v.extract::<bool>(py))
                    .unwrap_or(true);
                (batch, columnar, min_bucket_arg, min_phase, max_phase, apply_host)
            });
        Self {
            callback,
            has_batch,
            has_columnar,
            has_min_pad_bucket,
            min_phase_days,
            max_phase_days,
            apply_host_extinction,
        }
    }

    fn build_instance_params_dict<'py>(
        py: Python<'py>,
        instance: &TransientInstance,
        times_mjd: &[f64],
        bands: &[Band],
    ) -> survey_sim::lightcurve::Result<Bound<'py, pyo3::types::PyDict>> {
        let params_dict = pyo3::types::PyDict::new(py);
        let err = |e: pyo3::PyErr| LightcurveError::PythonError(e.to_string());
        for (key, val) in &instance.model_params {
            params_dict.set_item(key, val).map_err(err)?;
        }
        params_dict.set_item("luminosity_distance", instance.d_l).map_err(err)?;
        params_dict.set_item("redshift", instance.z).map_err(err)?;
        params_dict.set_item("peak_abs_mag", instance.peak_abs_mag).map_err(err)?;
        params_dict.set_item("_obs_times_mjd", times_mjd.to_vec()).map_err(err)?;
        let obs_bands: Vec<String> = bands.iter().map(|b| b.to_string()).collect();
        params_dict.set_item("_obs_bands", obs_bands).map_err(err)?;
        params_dict.set_item("_t_exp", instance.t_exp).map_err(err)?;
        Ok(params_dict)
    }

    fn unpack_predict_tuple(
        &self,
        instance: &TransientInstance,
        tuple: &Bound<'_, pyo3::types::PyTuple>,
    ) -> survey_sim::lightcurve::Result<LightcurveEvaluation> {
        let err = |e: pyo3::PyErr| LightcurveError::PythonError(e.to_string());
        let py_times: Vec<f64> = tuple.get_item(0).map_err(err)?.extract().map_err(err)?;
        let py_mags_obj = tuple.get_item(1).map_err(err)?;
        let py_mags_dict = py_mags_obj
            .downcast::<pyo3::types::PyDict>()
            .map_err(|e| LightcurveError::PythonError(format!("Expected dict: {}", e)))?;
        let mut mags_per_band = HashMap::new();
        for (key, val) in py_mags_dict.iter() {
            mags_per_band.insert(
                key.extract::<String>().map_err(err)?,
                val.extract::<Vec<f64>>().map_err(err)?,
            );
        }
        self.apply_extinction(instance, &mut mags_per_band);
        Ok(python_result_to_evaluation(py_times, mags_per_band))
    }

    fn apply_extinction(
        &self,
        instance: &TransientInstance,
        mags_per_band: &mut HashMap<String, Vec<f64>>,
    ) {
        if instance.mw_extinction_av == 0.0
            && (!self.apply_host_extinction || instance.host_extinction_av == 0.0)
        {
            return;
        }
        for (band_name, mags) in mags_per_band.iter_mut() {
            let mw_ext = extinction_in_band(instance.mw_extinction_av, band_name);
            let host_ext = if self.apply_host_extinction {
                host_extinction_in_band(instance.host_extinction_av, band_name, instance.z)
            } else {
                0.0
            };
            let total_ext = mw_ext + host_ext;
            if total_ext != 0.0 {
                for m in mags.iter_mut() {
                    if m.is_finite() && *m < 90.0 {
                        *m += total_ext;
                    }
                }
            }
        }
    }
}

impl LightcurveModel for PythonCallbackModel {
    fn evaluate(
        &self,
        instance: &TransientInstance,
        _times_mjd: &[f64],
        _bands: &[Band],
    ) -> survey_sim::lightcurve::Result<LightcurveEvaluation> {
        Python::with_gil(|py| {
            let params_dict = Self::build_instance_params_dict(py, instance, _times_mjd, _bands)?;
            let result = self
                .callback
                .call_method1(py, "predict", (params_dict,))
                .map_err(|e| LightcurveError::PythonError(e.to_string()))?;
            let tuple = result
                .downcast_bound::<pyo3::types::PyTuple>(py)
                .map_err(|e| LightcurveError::PythonError(format!("Expected tuple: {}", e)))?;
            self.unpack_predict_tuple(instance, tuple)
        })
    }

    fn requires_gil(&self) -> bool {
        true
    }

    fn supports_batch(&self) -> bool {
        self.has_batch
    }

    fn max_phase_days(&self) -> f64 {
        self.max_phase_days
    }

    fn min_phase_days(&self) -> f64 {
        self.min_phase_days
    }

    fn batch_evaluate(
        &self,
        instances: &[&TransientInstance],
        times_mjd: &[&[f64]],
        bands: &[&[Band]],
    ) -> Vec<survey_sim::lightcurve::Result<LightcurveEvaluation>> {
        self.batch_evaluate_with_min_bucket(instances, times_mjd, bands, 64)
    }

    fn batch_evaluate_with_min_bucket(
        &self,
        instances: &[&TransientInstance],
        times_mjd: &[&[f64]],
        bands: &[&[Band]],
        min_bucket: usize,
    ) -> Vec<survey_sim::lightcurve::Result<LightcurveEvaluation>> {
        if !self.has_batch {
            return instances
                .iter()
                .zip(times_mjd.iter())
                .zip(bands.iter())
                .map(|((inst, t), b)| self.evaluate(inst, t, b))
                .collect();
        }

        // Fast columnar path: pass arrays instead of 66K dicts.
        if self.has_columnar {
            return self.batch_evaluate_columnar(instances, times_mjd, bands, min_bucket);
        }

        // Legacy dict-based path.
        self.batch_evaluate_dicts(instances, times_mjd, bands)
    }
}

impl PythonCallbackModel {
    /// Fast columnar path: pass numpy arrays instead of per-transient dicts.
    fn batch_evaluate_columnar(
        &self,
        instances: &[&TransientInstance],
        times_mjd: &[&[f64]],
        bands: &[&[Band]],
        min_bucket: usize,
    ) -> Vec<survey_sim::lightcurve::Result<LightcurveEvaluation>> {
        Python::with_gil(|py| {
            let n = instances.len();

            // Build columnar arrays.
            let redshifts: Vec<f64> = instances.iter().map(|i| i.z).collect();
            let d_ls: Vec<f64> = instances.iter().map(|i| i.d_l).collect();
            let peak_mags: Vec<f64> = instances.iter().map(|i| i.peak_abs_mag).collect();
            let t_exps: Vec<f64> = instances.iter().map(|i| i.t_exp).collect();

            // Collect model param names (from first instance).
            let param_names: Vec<String> = if n > 0 {
                instances[0].model_params.keys().cloned().collect()
            } else {
                vec![]
            };
            let param_arrays: Vec<Vec<f64>> = param_names
                .iter()
                .map(|name| {
                    instances
                        .iter()
                        .map(|inst| inst.model_params.get(name).copied().unwrap_or(0.0))
                        .collect()
                })
                .collect();

            // Flatten obs times and collect only unique band names (adapters only inspect `set(obs_bands_flat)`).
            let obs_counts: Vec<i64> = times_mjd.iter().map(|t| t.len() as i64).collect();
            let total_obs_cap: usize = times_mjd.iter().map(|t| t.len()).sum();
            let mut obs_times_flat: Vec<f64> = Vec::with_capacity(total_obs_cap);
            for t in times_mjd {
                obs_times_flat.extend_from_slice(t);
            }
            let mut seen_bands: HashSet<&str> = HashSet::with_capacity(8);
            let mut unique_bands: Vec<String> = Vec::with_capacity(8);
            for band_slice in bands {
                for band in *band_slice {
                    if seen_bands.insert(band.0.as_str()) {
                        unique_bands.push(band.0.clone());
                    }
                }
            }

            // Pass contiguous Rust buffers as zero-copy NumPy 1D arrays.
            let py_redshifts = PyArray1::from_vec(py, redshifts);
            let py_dls = PyArray1::from_vec(py, d_ls);
            let py_peak_mags = PyArray1::from_vec(py, peak_mags);
            let py_param_names = pyo3::types::PyList::new(py, &param_names)
                .expect("Failed to create param names list");
            let py_param_arrays = pyo3::types::PyList::new(
                py,
                param_arrays.into_iter().map(|a| PyArray1::from_vec(py, a)),
            )
            .expect("Failed to create param arrays list");
            let py_obs_times = PyArray1::from_vec(py, obs_times_flat);
            let py_obs_counts = PyArray1::from_vec(py, obs_counts);
            let py_t_exps = PyArray1::from_vec(py, t_exps);

            let result = if self.has_min_pad_bucket && min_bucket > 64 {
                self.callback.call_method(
                    py,
                    "batch_evaluate_arrays",
                    (
                        py_redshifts,
                        py_dls,
                        py_peak_mags,
                        py_param_names,
                        py_param_arrays,
                        py_obs_times,
                        unique_bands,
                        py_obs_counts,
                        py_t_exps,
                        min_bucket,
                    ),
                    None,
                )
            } else {
                self.callback.call_method(
                    py,
                    "batch_evaluate_arrays",
                    (
                        py_redshifts,
                        py_dls,
                        py_peak_mags,
                        py_param_names,
                        py_param_arrays,
                        py_obs_times,
                        unique_bands,
                        py_obs_counts,
                        py_t_exps,
                    ),
                    None,
                )
            };
            let result = match result {
                Ok(r) => r,
                Err(e) => {
                    let msg = format!("batch_evaluate_arrays failed: {}", e);
                    return (0..n)
                        .map(|_| Err(LightcurveError::PythonError(msg.clone())))
                        .collect();
                }
            };

            // Unpack flat return: (obs_times_flat, {band: flat_mags}, obs_counts)
            let tuple = match result.downcast_bound::<pyo3::types::PyTuple>(py) {
                Ok(t) => t,
                Err(e) => {
                    let msg = format!("Expected tuple: {}", e);
                    return (0..n)
                        .map(|_| Err(LightcurveError::PythonError(msg.clone())))
                        .collect();
                }
            };

            enum FlatBuf<'a> {
                Numpy(PyReadonlyArray1<'a, f64>, Vec<f64>),
                Owned(Vec<f64>),
            }
            impl<'a> FlatBuf<'a> {
                fn as_slice(&self) -> &[f64] {
                    match self {
                        FlatBuf::Numpy(arr, fallback) => arr.as_slice().unwrap_or(fallback.as_slice()),
                        FlatBuf::Owned(v) => v.as_slice(),
                    }
                }
            }
            fn bind_f64_buf<'a>(obj: Bound<'a, PyAny>) -> FlatBuf<'a> {
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'a, f64>>() {
                    if arr.as_slice().is_ok() {
                        return FlatBuf::Numpy(arr, Vec::new());
                    }
                    let fallback = arr.as_array().iter().copied().collect();
                    return FlatBuf::Owned(fallback);
                }
                FlatBuf::Owned(obj.extract::<Vec<f64>>().unwrap_or_default())
            }

            let all_times_buf = tuple
                .get_item(0)
                .map(bind_f64_buf)
                .unwrap_or_else(|_| FlatBuf::Owned(Vec::new()));
            let all_times = all_times_buf.as_slice();

            let mags_dict = match tuple.get_item(1).and_then(|v| {
                v.downcast::<pyo3::types::PyDict>().map(|d| d.clone()).map_err(|e| e.into())
            }) {
                Ok(d) => d,
                Err(e) => {
                    let msg = format!("Expected mags dict: {}", e);
                    return (0..n)
                        .map(|_| Err(LightcurveError::PythonError(msg.clone())))
                        .collect();
                }
            };
            let ret_counts: Vec<i64> = tuple
                .get_item(2)
                .and_then(|v| {
                    if let Ok(arr) = v.extract::<PyReadonlyArray1<'_, i64>>() {
                        Ok(arr.as_array().iter().copied().collect())
                    } else {
                        v.extract::<Vec<i64>>()
                    }
                })
                .unwrap_or_default();

            // Bind flat magnitude views/vectors per band.
            let mut flat_mags: Vec<(String, FlatBuf<'_>)> = Vec::with_capacity(mags_dict.len());
            for (key, val) in mags_dict.iter() {
                let band_name: String = key
                    .extract()
                    .map_err(|e| LightcurveError::PythonError(e.to_string()))
                    .unwrap_or_default();
                flat_mags.push((band_name, bind_f64_buf(val)));
            }

            // Split flat arrays into per-transient evaluations.
            let mut offset = 0usize;
            (0..n)
                .map(|i| {
                    let count = ret_counts[i] as usize;
                    let times_slice = all_times[offset..offset + count].to_vec();
                    let mut mags_per_band = HashMap::with_capacity(flat_mags.len());
                    for (band, buf) in &flat_mags {
                        let s = buf.as_slice();
                        mags_per_band.insert(band.clone(), s[offset..offset + count].to_vec());
                    }
                    self.apply_extinction(instances[i], &mut mags_per_band);
                    offset += count;
                    Ok(python_result_to_evaluation(times_slice, mags_per_band))
                })
                .collect()
        })
    }

    /// Legacy dict-based batch evaluation path.
    fn batch_evaluate_dicts(
        &self,
        instances: &[&TransientInstance],
        times_mjd: &[&[f64]],
        bands: &[&[Band]],
    ) -> Vec<survey_sim::lightcurve::Result<LightcurveEvaluation>> {
        Python::with_gil(|py| {
            let params_list = pyo3::types::PyList::empty(py);
            for (i, inst) in instances.iter().enumerate() {
                if let Ok(params_dict) = Self::build_instance_params_dict(py, inst, times_mjd[i], bands[i]) {
                    let _ = params_list.append(params_dict);
                }
            }

            let result = match self
                .callback
                .call_method1(py, "batch_predict", (params_list,))
            {
                Ok(r) => r,
                Err(e) => {
                    let msg = format!("batch_predict failed: {}", e);
                    return (0..instances.len())
                        .map(|_| Err(LightcurveError::PythonError(msg.clone())))
                        .collect();
                }
            };

            let py_list = match result.downcast_bound::<pyo3::types::PyList>(py) {
                Ok(l) => l,
                Err(e) => {
                    let msg = format!("Expected list: {}", e);
                    return (0..instances.len())
                        .map(|_| Err(LightcurveError::PythonError(msg.clone())))
                        .collect();
                }
            };

            py_list
                .iter()
                .enumerate()
                .map(|(idx, item)| {
                    let tuple = item
                        .downcast::<pyo3::types::PyTuple>()
                        .map_err(|e| LightcurveError::PythonError(format!("Expected tuple: {}", e)))?;
                    self.unpack_predict_tuple(instances[idx], tuple)
                })
                .collect()
        })
    }
}

/// Relativistic GRB afterglow blastwave model computed in parallel Rust.
///
/// Integrates coupled forward-reverse shock hydrodynamics and synchrotron radiation
/// (Sari, Piran & Narayan 1998, https://ui.adsabs.harvard.edu/abs/1998ApJ...497L..17S/abstract)
/// over the Equal Arrival Time Surface (EATS; Granot et al. 1999).
///
/// Parameters
/// ----------
/// radiation_model : str, default "sync_ssa_smooth"
///     Synchrotron radiation prescription ("sync", "sync_smooth", "sync_ssa",
///     "sync_ssa_smooth", "sync_dnp", or "sync_ssc").
/// band_frequencies : dict[str, float] or None, default None
///     Mapping from survey band name to effective frequency in Hz. Defaults to
///     standard Rubin, ZTF, Argus, and Johnson-Cousins frequencies.
/// max_phase_days : float, default 100.0
///     Maximum rest-frame phase in days past burst before clamping to 99.0 mag.
#[pyclass]
#[pyo3(name = "BlastwaveModel")]
pub struct PyBlastwaveModel {
    pub(crate) radiation_model: String,
    pub(crate) band_frequencies: HashMap<String, f64>,
    pub(crate) max_phase_days: f64,
}

#[pymethods]
impl PyBlastwaveModel {
    #[new]
    #[pyo3(signature = (radiation_model="sync_ssa_smooth", band_frequencies=None, max_phase_days=100.0))]
    fn new(
        radiation_model: &str,
        band_frequencies: Option<HashMap<String, f64>>,
        max_phase_days: f64,
    ) -> Self {
        let freqs = match band_frequencies {
            Some(m) if !m.is_empty() => m,
            _ => BlastwaveModel::default_band_frequencies(),
        };
        Self {
            radiation_model: radiation_model.to_string(),
            band_frequencies: freqs,
            max_phase_days,
        }
    }
}

impl PyBlastwaveModel {
    pub fn to_model(&self) -> BlastwaveModel {
        BlastwaveModel::new(&self.radiation_model, self.band_frequencies.clone())
            .with_max_phase(self.max_phase_days)
    }
}

#[pymethods]
impl PyBlastwaveModel {
    /// Evaluate the blastwave model for a single GRB at given observation times.
    ///
    /// Parameters
    /// ----------
    /// params : dict
    ///     GRB physical parameters. Required keys:
    ///     ``Eiso``, ``Gamma_0``, ``theta_v``, ``logthc``, ``logn0``,
    ///     ``logepse``, ``logepsB``, ``p``, ``av``,
    ///     ``p_rvs``, ``logepse_rvs``, ``logepsB_rvs``.
    /// z : float
    ///     Source redshift.
    /// d_l_mpc : float
    ///     Luminosity distance in Mpc.
    /// times_s : list[float]
    ///     Observer-frame times in seconds since explosion.
    /// band : str
    ///     Band name (must be in ``band_frequencies``).
    ///
    /// Returns
    /// -------
    /// list[float]
    ///     Flux density in mJy at each time.
    #[pyo3(signature = (params, z, d_l_mpc, times_s, band))]
    fn evaluate_flux(
        &self,
        params: HashMap<String, f64>,
        z: f64,
        d_l_mpc: f64,
        times_s: Vec<f64>,
        band: String,
    ) -> PyResult<Vec<f64>> {
        use blastwave::afterglow::afterglow::Afterglow;
        use blastwave::afterglow::eats::EATS;
        use blastwave::afterglow::models::{Dict, get_radiation_model};
        use blastwave::constants::MPC;
        use blastwave::hydro::sim_box::SimBox;

        let freq = *self.band_frequencies.get(&band).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyKeyError, _>(
                format!("Band '{}' not in band_frequencies", band),
            )
        })?;

        let get = |key: &str| -> PyResult<f64> {
            params.get(key).copied().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyKeyError, _>(
                    format!("Missing parameter: {}", key),
                )
            })
        };

        let eiso = get("Eiso")?;
        let gamma_0 = get("Gamma_0")?;
        let theta_v = get("theta_v")?;
        let logthc = get("logthc")?;
        let logn0 = get("logn0")?;
        let logepse = get("logepse")?;
        let logepsb = get("logepsB")?;
        let p = get("p")?;
        let p_rs = get("p_rvs")?;
        let logepse_rs = get("logepse_rvs")?;
        let logepsb_rs = get("logepsB_rvs")?;

        let theta_c = 10.0_f64.powf(logthc);
        let n0 = 10.0_f64.powf(logn0);
        let eps_e = 10.0_f64.powf(logepse);
        let eps_b = 10.0_f64.powf(logepsb);
        let eps_e_rs = 10.0_f64.powf(logepse_rs);
        let eps_b_rs = 10.0_f64.powf(logepsb_rs);

        let d_cm = d_l_mpc * MPC;

        // Filter valid times (positive only).
        let valid_times: Vec<(usize, f64)> = times_s
            .iter()
            .enumerate()
            .filter(|(_, &t)| t > 0.0)
            .map(|(i, &t)| (i, t))
            .collect();

        if valid_times.is_empty() {
            return Ok(vec![0.0; times_s.len()]);
        }

        // The PDE must extend far beyond query times for EATS to work correctly.
        let tmax = 1e10;

        // Build jet config and solve.
        let config = survey_sim::lightcurve::blastwave_model::build_jet_config(
            eiso, gamma_0, theta_c, n0, p, eps_e, eps_b, p_rs, eps_e_rs, eps_b_rs, tmax,
        );
        let mut sim_box = SimBox::new(&config);
        sim_box.solve_pde();

        let theta_data = sim_box.get_theta();
        let t_data = &sim_box.ts;
        let y_data = &sim_box.ys;
        let rs_data = sim_box.ys_rs.as_ref();
        let eats = EATS::new(theta_data, t_data);
        let tool = sim_box.tool();

        let _radiation_model = get_radiation_model(&self.radiation_model).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                format!("Unknown radiation model: {}", self.radiation_model),
            )
        })?;

        // Configure Afterglow for EATS integration.
        let mut afterglow = Afterglow::new();
        let mut ag_params = Dict::new();
        ag_params.insert("theta_v".into(), theta_v);
        ag_params.insert("d".into(), d_l_mpc);
        ag_params.insert("z".into(), z);
        ag_params.insert("eps_e".into(), eps_e);
        ag_params.insert("eps_b".into(), eps_b);
        ag_params.insert("p".into(), p);
        afterglow.config_parameters(ag_params);
        afterglow.config_intensity(&self.radiation_model);

        if rs_data.is_some() {
            let mut rs_ag_params = Dict::new();
            rs_ag_params.insert("theta_v".into(), theta_v);
            rs_ag_params.insert("d".into(), d_l_mpc);
            rs_ag_params.insert("z".into(), z);
            rs_ag_params.insert("eps_e".into(), eps_e_rs);
            rs_ag_params.insert("eps_b".into(), eps_b_rs);
            rs_ag_params.insert("p".into(), p_rs);
            afterglow.config_rs_parameters(rs_ag_params);
        }

        let flux_factor = (1.0 + z) / (4.0 * std::f64::consts::PI * d_cm * d_cm);

        // Build output array.
        let mut flux_mjy = vec![0.0_f64; times_s.len()];
        for &(orig_idx, t_s) in &valid_times {
            let lum = if let Some(rs) = rs_data {
                afterglow.luminosity_total(
                    t_s, freq, 1e-3, 100, true,
                    &eats, y_data, rs, t_data, theta_data, tool,
                )
            } else {
                afterglow.luminosity(
                    t_s, freq, 1e-3, 100, true,
                    &eats, y_data, t_data, theta_data, tool,
                )
            };
            let f_nu = lum * flux_factor;
            flux_mjy[orig_idx] = f_nu / 1e-26;
        }

        Ok(flux_mjy)
    }
}

/// Interpolate per-transient observer-frame magnitude grids onto flattened survey visit times in parallel.
#[pyfunction]
fn interpolate_batch_grids<'py>(
    py: Python<'py>,
    model_times_batch: PyReadonlyArray2<'py, f64>,
    model_mags_list: Vec<(String, PyReadonlyArray2<'py, f64>)>,
    obs_times_flat: PyReadonlyArray1<'py, f64>,
    obs_counts: PyReadonlyArray1<'py, i64>,
    redshifts: PyReadonlyArray1<'py, f64>,
    t_exps: PyReadonlyArray1<'py, f64>,
    max_phase_days: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t_view = model_times_batch.as_array();
    let (n, t_len) = t_view.dim();
    let times_flat: Cow<'_, [f64]> = model_times_batch
        .as_slice()
        .map(Cow::Borrowed)
        .unwrap_or_else(|_| Cow::Owned(model_times_batch.as_array().iter().copied().collect()));
    let obs_t: Cow<'_, [f64]> = obs_times_flat
        .as_slice()
        .map(Cow::Borrowed)
        .unwrap_or_else(|_| Cow::Owned(obs_times_flat.as_array().iter().copied().collect()));
    let zs: Cow<'_, [f64]> = redshifts
        .as_slice()
        .map(Cow::Borrowed)
        .unwrap_or_else(|_| Cow::Owned(redshifts.as_array().iter().copied().collect()));
    let texps: Cow<'_, [f64]> = t_exps
        .as_slice()
        .map(Cow::Borrowed)
        .unwrap_or_else(|_| Cow::Owned(t_exps.as_array().iter().copied().collect()));
    let counts_view = obs_counts.as_array();
    let mut trans_idx = Vec::with_capacity(obs_t.len());
    for i in 0..n {
        let c = counts_view[i].max(0) as usize;
        trans_idx.resize(trans_idx.len() + c, i);
    }
    let total_obs = trans_idx.len();
    let bands: Vec<(String, Cow<'_, [f64]>)> = model_mags_list
        .iter()
        .map(|(b, arr)| {
            let cow = arr
                .as_slice()
                .map(Cow::Borrowed)
                .unwrap_or_else(|_| Cow::Owned(arr.as_array().iter().copied().collect()));
            (b.clone(), cow)
        })
        .collect();

    let interpolated: Vec<(&str, Vec<f64>)> = py.allow_threads(|| {
        if total_obs == 0 || n == 0 || t_len < 2 {
            return bands.iter().map(|(b, _)| (b.as_str(), Vec::new())).collect();
        }
        let interp_meta: Vec<(usize, usize, f64, bool)> = (0..total_obs)
            .into_par_iter()
            .map(|k| {
                let ti = trans_idx[k];
                let row_off = ti * t_len;
                let row_t = &times_flat[row_off..row_off + t_len];
                let obs_el = obs_t[k] - texps[ti];
                let t_min = row_t[0];
                let t_max = row_t[t_len - 1];
                let t_upper = t_max.min(max_phase_days * (1.0 + zs[ti]));
                let t_lower = 0.0_f64.max(t_min);
                let oob = obs_el < t_lower || obs_el > t_upper;
                let obs_c = if obs_el < t_min { t_min } else if obs_el > t_max { t_max } else { obs_el };
                let pos = row_t.partition_point(|&g| g < obs_c);
                let idx = (pos as isize - 1).clamp(0, (t_len as isize) - 2) as usize;
                let idx1 = (idx + 1).min(t_len - 1);
                let diff = row_t[idx1] - row_t[idx];
                let dt = if diff == 0.0 { 1.0 } else { diff };
                let w = (obs_c - row_t[idx]) / dt;
                (row_off + idx, row_off + idx1, w, oob)
            })
            .collect();

        bands
            .par_iter()
            .map(|(b, m_slice)| {
                let vals = interp_meta
                    .iter()
                    .map(|&(i0, i1, w, oob)| {
                        if oob {
                            99.0
                        } else {
                            let m0 = m_slice[i0];
                            m0 + w * (m_slice[i1] - m0)
                        }
                    })
                    .collect();
                (b.as_str(), vals)
            })
            .collect()
    });

    let out = PyDict::new(py);
    for (b, vals) in interpolated {
        out.set_item(b, PyArray1::from_vec(py, vals))?;
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMetzgerKNModel>()?;
    m.add_class::<PyBlastwaveModel>()?;
    m.add_class::<PyParametricModel>()?;
    m.add_function(wrap_pyfunction!(interpolate_batch_grids, m)?)?;
    Ok(())
}
