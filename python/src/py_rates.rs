use pyo3::prelude::*;
use pyo3::types::PyDict;

use survey_sim::efficiency::imposters::{
    ImposterPopulation, KilonovaImposterAnalysis, KilonovaSignal,
};
use survey_sim::efficiency::tde::{
    compute_tde_rate, compute_tde_rate_multiband, BhmfModel, TdeLuminosityFunction, TdeRateSurvey,
};
use survey_sim::instrument::{BandConfig, InstrumentConfig};
use survey_sim::lightcurve::kcorrection;
use survey_sim::types::Cosmology;

/// Analytical Tidal Disruption Event (TDE) rate forecast across optical/NIR surveys.
///
/// Implements the Karmen et al. (2026) volumetric integral folding Yao et al. (2023,
/// https://ui.adsabs.harvard.edu/abs/2023ApJ...955L...6Y/abstract) TDE luminosity
/// functions, Illustris/Shankar black hole mass functions, and broadband K-corrections.
///
/// Parameters
/// ----------
/// temperature_k : float, default 0.0
///     Blackbody SED temperature in Kelvin used for broadband K-corrections (0 disables K-corr).
/// n_mc : int, default 200
///     Number of Monte Carlo parameter draws propagating LF and evolution uncertainties.
/// seed : int, default 42
///     RNG seed for reproducible credible intervals.
#[pyclass]
#[pyo3(name = "TdeRateForecast")]
pub struct PyTdeRateForecast {
    temperature_k: f64,
    n_mc: usize,
    seed: u64,
}

#[pymethods]
impl PyTdeRateForecast {
    #[new]
    #[pyo3(signature = (temperature_k=0.0, n_mc=200, seed=42))]
    fn new(temperature_k: f64, n_mc: usize, seed: u64) -> Self {
        Self {
            temperature_k,
            n_mc,
            seed,
        }
    }

    /// Compute TDE rate for a built-in survey configuration (Karmen et al. 2026 Table 1).
    ///
    /// survey_name: one of "rubin", "rubin_ddf", "roman_wide", "roman_deep"
    /// bhmf_model: "illustris", "shankar", "illustris_tabulated", or "shankar_tabulated"
    #[pyo3(signature = (survey_name, bhmf_model="illustris"))]
    fn compute_rate<'py>(
        &self,
        py: Python<'py>,
        survey_name: &str,
        bhmf_model: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (survey, extra_filters) = builtin_survey(survey_name).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown survey '{}'. Use: rubin, rubin_ddf, roman_wide, roman_deep",
                survey_name
            ))
        })?;
        let bhmf = parse_bhmf(bhmf_model)?;
        let cosmo = Cosmology::default();
        let lf = TdeLuminosityFunction::yao2023_full();

        let result = compute_tde_rate_multiband(
            &survey,
            &extra_filters,
            &lf,
            &bhmf,
            &cosmo,
            self.temperature_k,
            self.n_mc,
            self.seed,
        );

        let dict = PyDict::new(py);
        dict.set_item("N_median", result.n_median)?;
        dict.set_item("N_16", result.n_16)?;
        dict.set_item("N_84", result.n_84)?;
        dict.set_item("z_median", result.z_median)?;
        dict.set_item("z_mean", result.z_mean)?;
        dict.set_item("z_max", result.z_max)?;
        dict.set_item("survey", survey.name.clone())?;
        dict.set_item("bhmf", bhmf_model)?;
        Ok(dict)
    }

    /// Compute TDE rate with custom survey parameters.
    #[pyo3(signature = (name, area_deg2, depth, central_wavelength_nm, width_nm,
                         bhmf_model="illustris", is_time_domain=true, seasonal_coverage=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn compute_rate_custom<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        area_deg2: f64,
        depth: f64,
        central_wavelength_nm: f64,
        width_nm: f64,
        bhmf_model: &str,
        is_time_domain: bool,
        seasonal_coverage: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let survey = TdeRateSurvey {
            name: name.to_string(),
            area_deg2,
            best_filter: BandConfig {
                central_wavelength_nm,
                width_nm,
                typical_seeing_arcsec: 1.0,
                single_visit_depth: depth,
                sky_brightness: 22.0,
            },
            m_limit: depth,
            is_time_domain,
            seasonal_coverage,
        };
        let bhmf = parse_bhmf(bhmf_model)?;
        let cosmo = Cosmology::default();
        let lf = TdeLuminosityFunction::default();

        let result =
            compute_tde_rate(&survey, &lf, &bhmf, &cosmo, self.temperature_k, self.n_mc, self.seed);

        let dict = PyDict::new(py);
        dict.set_item("N_median", result.n_median)?;
        dict.set_item("N_16", result.n_16)?;
        dict.set_item("N_84", result.n_84)?;
        dict.set_item("z_median", result.z_median)?;
        dict.set_item("z_mean", result.z_mean)?;
        dict.set_item("z_max", result.z_max)?;
        dict.set_item("survey", name)?;
        dict.set_item("bhmf", bhmf_model)?;
        Ok(dict)
    }
}

/// Broadband K-correction for a blackbody SED through a filter.
///
/// Returns K(z) such that m_obs = M + mu + K.
#[pyfunction]
#[pyo3(signature = (z, temperature_k, central_wavelength_nm, width_nm))]
fn blackbody_k_correction(
    z: f64,
    temperature_k: f64,
    central_wavelength_nm: f64,
    width_nm: f64,
) -> f64 {
    let band = BandConfig {
        central_wavelength_nm,
        width_nm,
        typical_seeing_arcsec: 1.0,
        single_visit_depth: 25.0,
        sky_brightness: 22.0,
    };
    kcorrection::k_correction_blackbody(temperature_k, &band, z)
}

/// K-correction for a blackbody through a named band of a built-in instrument.
///
/// instrument: "rubin", "ztf", "roman", "ultrasat", "uvex", "argus"
#[pyfunction]
#[pyo3(signature = (z, temperature_k, instrument, band_name))]
fn blackbody_k_correction_instrument(
    z: f64,
    temperature_k: f64,
    instrument: &str,
    band_name: &str,
) -> PyResult<f64> {
    let inst = builtin_instrument(instrument).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unknown instrument '{}'", instrument
        ))
    })?;
    kcorrection::k_correction_blackbody_named(temperature_k, &inst, band_name, z).ok_or_else(
        || {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Band '{}' not found in instrument '{}'",
                band_name, instrument
            ))
        },
    )
}

fn parse_bhmf(name: &str) -> PyResult<BhmfModel> {
    match name {
        "illustris" => Ok(BhmfModel::Illustris),
        "shankar" => Ok(BhmfModel::Shankar),
        "illustris_tabulated" => Ok(BhmfModel::IllustrisTabulated),
        "shankar_tabulated" => Ok(BhmfModel::ShankarTabulated),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unknown BHMF model '{}'. Use 'illustris', 'shankar', 'illustris_tabulated', or 'shankar_tabulated'",
            name
        ))),
    }
}

fn builtin_instrument(name: &str) -> Option<InstrumentConfig> {
    match name {
        "rubin" => Some(InstrumentConfig::rubin()),
        "ztf" => Some(InstrumentConfig::ztf()),
        "roman" => Some(InstrumentConfig::roman()),
        "ultrasat" => Some(InstrumentConfig::ultrasat()),
        "uvex" => Some(InstrumentConfig::uvex()),
        "argus" => Some(InstrumentConfig::argus()),
        _ => None,
    }
}

fn builtin_survey(name: &str) -> Option<(TdeRateSurvey, Vec<(BandConfig, f64)>)> {
    // Note: Karmen et al. (2026, Section 3) require TDE peak 1 mag brighter than single-visit
    // 5-sigma depth (`m_limit = single_visit_depth - 1.0`) for multi-epoch classification, and
    // adopt the ROTAC (2025) Roman HLTDS Wide (`F062, F087, F106, F129`) and Deep (`F106, F129, F158, F184`)
    // multi-band filter tiers.
    match name {
        "rubin" => {
            let inst = InstrumentConfig::rubin();
            let band = inst.bands.get("g")?.clone();
            let m_lim = band.single_visit_depth - 1.0; // 24.0
            let extras: Vec<(BandConfig, f64)> = ["u", "r", "i", "z", "y"]
                .iter()
                .filter_map(|b| {
                    let bc = inst.bands.get(*b)?.clone();
                    let ml = bc.single_visit_depth - 1.0;
                    Some((bc, ml))
                })
                .collect();
            Some((
                TdeRateSurvey {
                    name: "Rubin (LSST)".to_string(),
                    area_deg2: 18000.0,
                    best_filter: band,
                    m_limit: m_lim,
                    is_time_domain: true,
                    seasonal_coverage: 1.0,
                },
                extras,
            ))
        }
        "rubin_ddf" => {
            let inst = InstrumentConfig::rubin();
            let band = inst.bands.get("g")?.clone();
            let ddf_g = BandConfig {
                single_visit_depth: 26.0,
                ..band
            };
            Some((
                TdeRateSurvey {
                    name: "Rubin (LSST deep drilling)".to_string(),
                    area_deg2: 50.0,
                    best_filter: ddf_g,
                    m_limit: 25.0,
                    is_time_domain: true,
                    seasonal_coverage: 0.5,
                },
                Vec::new(),
            ))
        }
        "roman_wide" => {
            let inst = InstrumentConfig::roman();
            let f062 = inst.bands.get("F062")?.clone();
            let m_lim = f062.single_visit_depth - 1.0; // 24.95
            let extras: Vec<(BandConfig, f64)> = ["F087", "F106", "F129"]
                .iter()
                .filter_map(|b| {
                    let bc = inst.bands.get(*b)?.clone();
                    let ml = bc.single_visit_depth - 1.0;
                    Some((bc, ml))
                })
                .collect();
            Some((
                TdeRateSurvey {
                    name: "Roman HLTDS (wide tier)".to_string(),
                    area_deg2: 19.0,
                    best_filter: f062,
                    m_limit: m_lim,
                    is_time_domain: true,
                    seasonal_coverage: 1.0,
                },
                extras,
            ))
        }
        "roman_deep" => {
            // ROTAC (2025) Roman HLTDS Deep NIR filter tier: F106, F129, F158, F184 (+1.0 mag deeper than Wide,
            // with 1.0 mag peak-above-limit requirement -> m_limit = deep_single_visit - 1.0).
            let inst = InstrumentConfig::roman();
            let f106 = BandConfig {
                single_visit_depth: 26.20,
                ..inst.bands.get("F106")?.clone()
            };
            let f129 = BandConfig {
                single_visit_depth: 26.65,
                ..inst.bands.get("F129")?.clone()
            };
            let f158 = BandConfig {
                single_visit_depth: 27.10,
                ..inst.bands.get("F158")?.clone()
            };
            let f184 = BandConfig {
                central_wavelength_nm: 1840.0,
                width_nm: 320.0,
                typical_seeing_arcsec: 0.17,
                single_visit_depth: 26.40,
                sky_brightness: 22.0,
            };
            Some((
                TdeRateSurvey {
                    name: "Roman HLTDS (deep tier)".to_string(),
                    area_deg2: 6.0,
                    best_filter: f106,
                    m_limit: 25.20,
                    is_time_domain: true,
                    seasonal_coverage: 1.0,
                },
                vec![(f129, 25.65), (f158, 26.10), (f184, 25.40)],
            ))
        }
        _ => None,
    }
}


/// Contamination, follow-up dilution, and decontaminated rate recovery for kilonova searches.
///
/// Quantifies candidate sample purity, False Discovery Rate (Benjamini & Hochberg 1995,
/// https://doi.org/10.1111/j.2517-6161.1995.tb02031.x), spectroscopic follow-up budget
/// dilution, Variance Inflation Factor (VIF), and decontaminated volumetric rate bounds.
/// Construct via ``for_survey()``, ``from_simulation_result()``, or ``from_counts()``.
#[pyclass]
#[pyo3(name = "KilonovaImposterAnalysis")]
#[derive(Clone)]
pub struct PyKilonovaImposterAnalysis {
    pub(crate) inner: KilonovaImposterAnalysis,
}

#[pymethods]
impl PyKilonovaImposterAnalysis {
    /// Construct imposter analysis using built-in survey presets (e.g. "ztf" or "lsst").
    #[staticmethod]
    #[pyo3(signature = (survey="ztf", volumetric_rate=45.0, signal_name="BNS Kilonova", default_sys_err=0.20, followup_budget=None))]
    pub fn for_survey(
        survey: &str,
        volumetric_rate: f64,
        signal_name: &str,
        default_sys_err: f64,
        followup_budget: Option<f64>,
    ) -> PyResult<Self> {
        let (vt, eff, imposters) = match survey.to_lowercase().as_str() {
            "ztf" => {
                // Refreshed post-64-quadrant footprint, Galactic dust, unbinned <VT>, and
                // two-component Piro+2021 + Arnett 56Ni SN IIb rejection (Andreoni et al. 2021 ZTFReST).
                let vt = 0.0068;
                let eff = 0.00042;
                let imp = vec![
                    ("Type IIb Shock Cooling".to_string(), 0.28, Some(default_sys_err)),
                    ("FBOT".to_string(), 0.22, Some(default_sys_err)),
                    ("Shocked Cocoon".to_string(), 0.11, Some(default_sys_err)),
                ];
                (vt, eff, imp)
            }
            "lsst" | "rubin" => {
                // Refreshed post-9.62 deg^2 exact circular FoV, Galactic dust, unbinned <VT>,
                // Madau-Dickinson SFR evolution, and two-component SN IIb rejection (Andreoni et al. 2022).
                let vt = 0.312;
                let eff = 0.00102;
                let imp = vec![
                    ("Type IIb Shock Cooling".to_string(), 38.0, Some(default_sys_err)),
                    ("FBOT".to_string(), 16.5, Some(default_sys_err)),
                    ("Shocked Cocoon".to_string(), 8.5, Some(default_sys_err)),
                    ("Subluminous SN Iax".to_string(), 3.5, Some(default_sys_err)),
                ];
                (vt, eff, imp)
            }
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown survey preset '{}'. Use 'ztf' or 'lsst'/'rubin'.",
                    other
                )));
            }
        };

        let expected_detections = volumetric_rate * vt;
        Ok(Self::from_counts(
            signal_name,
            volumetric_rate,
            expected_detections,
            vt,
            eff,
            imposters,
            followup_budget,
        ))
    }

    /// Construct imposter analysis explicitly from signal and imposter expected counts.
    #[staticmethod]
    #[pyo3(signature = (
        signal_name,
        volumetric_rate,
        expected_detections,
        effective_vt,
        overall_efficiency,
        imposters,
        followup_budget=None
    ))]
    pub fn from_counts(
        signal_name: &str,
        volumetric_rate: f64,
        expected_detections: f64,
        effective_vt: f64,
        overall_efficiency: f64,
        imposters: Vec<(String, f64, Option<f64>)>,
        followup_budget: Option<f64>,
    ) -> Self {
        let kn = KilonovaSignal::new(
            signal_name,
            volumetric_rate,
            expected_detections,
            effective_vt,
            overall_efficiency,
        );

        let imp_pops: Vec<ImposterPopulation> = imposters
            .into_iter()
            .map(|(name, count, sys_err)| {
                ImposterPopulation::from_count(&name, count, sys_err.unwrap_or(0.20))
            })
            .collect();

        let mut analysis = KilonovaImposterAnalysis::new(kn, imp_pops);
        if let Some(budget) = followup_budget {
            analysis = analysis.with_followup_budget(budget);
        }

        Self { inner: analysis }
    }

    /// Construct imposter analysis directly from a multi-population ``SimulationResult``.
    #[staticmethod]
    #[pyo3(signature = (result, signal_type="Kilonova", default_sys_err=0.20, followup_budget=None))]
    pub fn from_simulation_result(
        result: &crate::py_pipeline::PySimulationResult,
        signal_type: &str,
        default_sys_err: f64,
        followup_budget: Option<f64>,
    ) -> PyResult<Self> {
        result.analyze_imposters(signal_type, default_sys_err, followup_budget)
    }

    /// Construct imposter analysis from a list of ``RateSummary`` objects.
    #[staticmethod]
    #[pyo3(signature = (rate_summaries, signal_type="Kilonova", default_sys_err=0.20, followup_budget=None))]
    pub fn from_rate_summaries(
        rate_summaries: Vec<crate::py_pipeline::PyRateSummary>,
        signal_type: &str,
        default_sys_err: f64,
        followup_budget: Option<f64>,
    ) -> PyResult<Self> {
        let signal_summary = rate_summaries
            .iter()
            .find(|rs| rs.transient_type == signal_type)
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Signal transient type '{}' not found in rate summaries",
                    signal_type
                ))
            })?;

        let imposter_summaries: Vec<crate::py_pipeline::PyRateSummary> = rate_summaries
            .iter()
            .filter(|rs| rs.transient_type != signal_type)
            .cloned()
            .collect();

        signal_summary.analyze_imposters(None, Some(imposter_summaries), default_sys_err, followup_budget)
    }

    /// Signal transient name (e.g. ``"Kilonova"``, ``"BNS Kilonova"``).
    #[getter]
    pub fn signal_name(&self) -> String {
        self.inner.kilonova.name.clone()
    }

    /// Expected true signal detections over the survey duration.
    #[getter]
    pub fn signal_detections(&self) -> f64 {
        self.inner.metrics.signal_detections
    }

    /// Expected contaminating imposter detections summed across all background populations.
    #[getter]
    pub fn total_imposters(&self) -> f64 {
        self.inner.metrics.total_imposters
    }

    /// Total expected candidate triggers ``signal_detections + total_imposters``.
    #[getter]
    pub fn total_candidates(&self) -> f64 {
        self.inner.metrics.total_detections
    }

    /// Contamination ratio ``total_imposters / signal_detections``.
    #[getter]
    pub fn imposter_to_signal_ratio(&self) -> f64 {
        self.inner.metrics.imposter_to_signal_ratio
    }

    /// Sample purity (precision): ``signal_detections / total_candidates``.
    #[getter]
    pub fn purity(&self) -> f64 {
        self.inner.metrics.purity
    }

    /// False Discovery Rate (FDR = ``1 - purity``): fraction of candidates that are imposters.
    #[getter]
    pub fn false_discovery_rate(&self) -> f64 {
        self.inner.metrics.false_discovery_rate
    }

    /// Purity-weighted effective efficiency: ``raw_efficiency * purity``.
    #[getter]
    pub fn pure_efficiency(&self) -> f64 {
        self.inner.metrics.pure_efficiency
    }

    /// Uncontaminated signal detection efficiency ``N_det / N_sim``.
    #[getter]
    pub fn raw_efficiency(&self) -> f64 {
        self.inner.kilonova.overall_efficiency
    }

    /// Harmonic mean of purity and raw efficiency (``beta = 1``).
    #[getter]
    pub fn f1_score(&self) -> f64 {
        self.inner.metrics.f1_score
    }

    /// Compute the weighted ``F_beta`` score balancing raw efficiency and purity.
    pub fn f_beta(&self, beta: f64) -> f64 {
        self.inner.metrics.f_beta(beta)
    }

    /// Discovery significance figure of merit ``signal / sqrt(signal + total_imposters)``.
    #[getter]
    pub fn significance_fom(&self) -> f64 {
        self.inner.metrics.significance_fom
    }

    /// Naive volumetric rate recovered assuming all triggers are true signal (Gpc^-3 yr^-1).
    #[getter]
    pub fn naive_recovered_rate(&self) -> f64 {
        self.inner.rate_recovery.naive_recovered_rate
    }

    /// Absolute upward bias on naive recovered rate in Gpc^-3 yr^-1.
    #[getter]
    pub fn rate_bias_absolute(&self) -> f64 {
        self.inner.rate_recovery.rate_bias_absolute
    }

    /// Fractional bias ``(naive_recovered_rate - input_rate) / input_rate``.
    #[getter]
    pub fn rate_bias_fractional(&self) -> f64 {
        self.inner.rate_recovery.rate_bias_fractional
    }

    /// Naive 1-sigma Poisson rate interval ``(lo, hi)`` in Gpc^-3 yr^-1 ignoring contamination.
    #[getter]
    pub fn naive_poisson_1sig_interval(&self) -> (f64, f64) {
        self.inner.rate_recovery.naive_poisson_1sig_interval
    }

    /// Background-subtracted volumetric rate estimate in Gpc^-3 yr^-1.
    #[getter]
    pub fn decontaminated_recovered_rate(&self) -> f64 {
        self.inner.rate_recovery.decontaminated_recovered_rate
    }

    /// Decontaminated 1-sigma rate interval ``(lo, hi)`` in Gpc^-3 yr^-1 including systematic errors.
    #[getter]
    pub fn decontaminated_1sig_interval(&self) -> (f64, f64) {
        self.inner.rate_recovery.decontaminated_1sig_interval
    }

    /// Decontaminated 2-sigma rate interval ``(lo, hi)`` in Gpc^-3 yr^-1 including systematic errors.
    #[getter]
    pub fn decontaminated_2sig_interval(&self) -> (f64, f64) {
        self.inner.rate_recovery.decontaminated_2sig_interval
    }

    /// Variance Inflation Factor ``Var(R_decontam) / Var(R_ideal)`` from background subtraction.
    #[getter]
    pub fn variance_inflation_factor(&self) -> f64 {
        self.inner.rate_recovery.variance_inflation_factor
    }

    /// Uncertainty multiplier ``sqrt(VIF)`` relative to an imposter-free survey.
    #[getter]
    pub fn uncertainty_inflation_factor(&self) -> f64 {
        self.inner.rate_recovery.uncertainty_inflation_factor
    }

    /// True if the injected signal rate falls inside ``decontaminated_1sig_interval``.
    #[getter]
    pub fn consistent_1sig(&self) -> bool {
        self.inner.rate_recovery.consistent_1sig
    }

    /// True if the injected signal rate falls inside ``decontaminated_2sig_interval``.
    #[getter]
    pub fn consistent_2sig(&self) -> bool {
        self.inner.rate_recovery.consistent_2sig
    }

    /// Per-imposter breakdown as ``list[(name, expected_count)]``.
    #[getter]
    pub fn imposter_breakdown(&self) -> Vec<(String, f64)> {
        self.inner.metrics.imposter_breakdown.clone()
    }

    /// Return a new analysis incorporating spectroscopic follow-up budget dilution.
    pub fn with_followup_budget(&self, budget: f64) -> Self {
        Self {
            inner: self.inner.clone().with_followup_budget(budget),
        }
    }

    /// Follow-up budget dilution metrics dict, or None if no budget was configured.
    #[getter]
    pub fn followup_metrics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if let Some(ref fb) = self.inner.followup_budget {
            let dict = PyDict::new(py);
            dict.set_item("budget", fb.budget)?;
            dict.set_item("total_candidates", fb.total_candidates)?;
            dict.set_item("allocation_fraction", fb.allocation_fraction)?;
            dict.set_item("expected_confirmed_kn", fb.expected_confirmed_kn)?;
            dict.set_item("confirmed_efficiency", fb.confirmed_efficiency)?;
            dict.set_item("wasted_imposter_followups", fb.wasted_imposter_followups)?;
            dict.set_item("is_budget_exceeded", fb.is_budget_exceeded)?;
            Ok(Some(dict))
        } else {
            Ok(None)
        }
    }

    /// Export summary metrics and decontaminated rate recovery fields as a plain dict.
    pub fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("signal_name", self.inner.kilonova.name.clone())?;
        dict.set_item("signal_rate", self.inner.kilonova.volumetric_rate)?;
        dict.set_item("effective_vt", self.inner.kilonova.effective_vt)?;
        dict.set_item("signal_detections", self.inner.metrics.signal_detections)?;
        dict.set_item("total_imposters", self.inner.metrics.total_imposters)?;
        dict.set_item("total_candidates", self.inner.metrics.total_detections)?;
        dict.set_item("imposter_to_signal_ratio", self.inner.metrics.imposter_to_signal_ratio)?;
        dict.set_item("purity", self.inner.metrics.purity)?;
        dict.set_item("false_discovery_rate", self.inner.metrics.false_discovery_rate)?;
        dict.set_item("raw_efficiency", self.inner.kilonova.overall_efficiency)?;
        dict.set_item("pure_efficiency", self.inner.metrics.pure_efficiency)?;
        dict.set_item("f1_score", self.inner.metrics.f1_score)?;
        dict.set_item("significance_fom", self.inner.metrics.significance_fom)?;
        dict.set_item("naive_recovered_rate", self.inner.rate_recovery.naive_recovered_rate)?;
        dict.set_item("rate_bias_absolute", self.inner.rate_recovery.rate_bias_absolute)?;
        dict.set_item("rate_bias_fractional", self.inner.rate_recovery.rate_bias_fractional)?;
        dict.set_item("decontaminated_rate", self.inner.rate_recovery.decontaminated_recovered_rate)?;
        dict.set_item("variance_inflation_factor", self.inner.rate_recovery.variance_inflation_factor)?;
        dict.set_item("uncertainty_inflation_factor", self.inner.rate_recovery.uncertainty_inflation_factor)?;
        dict.set_item("consistent_2sig", self.inner.rate_recovery.consistent_2sig)?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!("{}", self.inner)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTdeRateForecast>()?;
    m.add_class::<PyKilonovaImposterAnalysis>()?;
    m.add_function(wrap_pyfunction!(blackbody_k_correction, m)?)?;
    m.add_function(wrap_pyfunction!(blackbody_k_correction_instrument, m)?)?;
    Ok(())
}
