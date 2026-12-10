use std::collections::HashMap;

use pyo3::prelude::*;

use survey_sim::detection::DetectionCriteria;

/// Selection cuts and noise model evaluated on simulated transient light curves.
///
/// Noise is added in linear flux density (sigma_F = F_5sig / 5, converted via the AB
/// microjansky zero point m_AB = 23.9 - 2.5*log10(F_uJy); Oke & Gunn 1983,
/// https://ui.adsabs.harvard.edu/abs/1983ApJ...266..713O/abstract) so threshold
/// detections stay unbiased and sub-threshold negative noise draws are handled physically.
///
/// Parameters
/// ----------
/// min_detections : int, default 2
///     Minimum number of visits passing the secondary SNR threshold.
/// min_bands : int, default 1
///     Minimum number of distinct filters with detections.
/// min_per_band : int, default 1
///     Minimum detections required within each counted band.
/// max_timespan_days : float, default 30.0
///     Maximum elapsed time (observer-frame days) spanned by detections (when
///     ``rolling_window_days`` is ``None``, acts as a single global span cap).
/// rolling_window_days : float or None, default None
///     Sliding time-window width (days) searching for any valid cluster of detections
///     satisfying count, band, and rate criteria.
/// snr_threshold : float, default 5.0
///     Primary signal-to-noise ratio (SNR) detection threshold.
/// snr_threshold_secondary : float or None, default None
///     Lower SNR threshold for secondary visits (defaults to ``snr_threshold``).
/// min_detections_primary : int, default 1
///     Minimum detections exceeding ``snr_threshold``.
/// min_time_separation_hours : float, default 0.0
///     Minimum separation between earliest and latest detections (hours) to reject cosmic-ray
///     or single-night coincidences.
/// require_fast_transient : bool, default False
///     If True, require rapid rise/fade magnitude rates (e.g. ZTFReST cuts; Andreoni et al. 2021,
///     https://ui.adsabs.harvard.edu/abs/2021ApJ...918...63A/abstract).
/// min_rise_rate : float, default 1.0
///     Minimum rise rate in mag/day when ``require_fast_transient=True`` (<= 0 disables).
/// min_fade_rate : float, default 0.3
///     Minimum decline rate in mag/day when ``require_fast_transient=True`` (<= 0 disables).
/// min_pre_peak_detections : int, default 0
///     Minimum detections strictly preceding the observed peak epoch.
/// min_post_peak_detections : int, default 0
///     Minimum detections strictly following the observed peak epoch.
/// min_phase_range_days : float, default 0.0
///     Minimum observed rest/observer baseline (days) across detections.
/// min_galactic_lat : float, default 0.0
///     Minimum absolute Galactic latitude |b| (deg) to exclude crowded Galactic plane fields.
/// spectroscopic_completeness_k : float, default 0.0
///     Logistic spectroscopic follow-up completeness slope k (mag^-1); 0 disables cut.
/// spectroscopic_completeness_m0 : float, default 19.46
///     Logistic spectroscopic follow-up 50% completeness magnitude m_0 (AB).
/// early_detection_fast_days : float, default 0.0
///     Maximum allowed days from explosion to first detection (0 disables cut).
/// rate_dedup_window_days : float or None, default None
///     Minimum temporal gap (days) separating visits for rate calculations (defaults to 2 hours).
/// stack_windows_s : list[float] or None, default None
///     Inverse-variance weighted flux co-add bin durations in seconds evaluated independently.
/// noiseless : bool, default False
///     If True, evaluate detections deterministically on noiseless model fluxes.
#[pyclass]
#[pyo3(name = "DetectionCriteria")]
pub struct PyDetectionCriteria {
    pub(crate) inner: DetectionCriteria,
}

#[pymethods]
impl PyDetectionCriteria {
    #[new]
    #[pyo3(signature = (
        min_detections=2,
        min_bands=1,
        min_per_band=1,
        max_timespan_days=30.0,
        rolling_window_days=None,
        snr_threshold=5.0,
        snr_threshold_secondary=None,
        min_detections_primary=1,
        min_time_separation_hours=0.0,
        require_fast_transient=false,
        min_rise_rate=1.0,
        min_fade_rate=0.3,
        min_pre_peak_detections=0,
        min_post_peak_detections=0,
        min_phase_range_days=0.0,
        min_galactic_lat=0.0,
        spectroscopic_completeness_k=0.0,
        spectroscopic_completeness_m0=19.46,
        early_detection_fast_days=0.0,
        rate_dedup_window_days=None,
        stack_windows_s=None,
        noiseless=false,
    ))]
    fn new(
        min_detections: usize,
        min_bands: usize,
        min_per_band: usize,
        max_timespan_days: f64,
        rolling_window_days: Option<f64>,
        snr_threshold: f64,
        snr_threshold_secondary: Option<f64>,
        min_detections_primary: usize,
        min_time_separation_hours: f64,
        require_fast_transient: bool,
        min_rise_rate: f64,
        min_fade_rate: f64,
        min_pre_peak_detections: usize,
        min_post_peak_detections: usize,
        min_phase_range_days: f64,
        min_galactic_lat: f64,
        spectroscopic_completeness_k: f64,
        spectroscopic_completeness_m0: f64,
        early_detection_fast_days: f64,
        rate_dedup_window_days: Option<f64>,
        stack_windows_s: Option<Vec<f64>>,
        noiseless: bool,
    ) -> Self {
        Self {
            inner: DetectionCriteria {
                min_detections,
                min_bands,
                min_per_band,
                max_timespan_days,
                rolling_window_days,
                snr_threshold,
                snr_threshold_secondary: snr_threshold_secondary.unwrap_or(snr_threshold),
                min_detections_primary,
                min_time_separation_hours,
                require_fast_transient,
                min_rise_rate,
                min_fade_rate,
                min_pre_peak_detections,
                min_post_peak_detections,
                min_phase_range_days,
                min_galactic_lat,
                spectroscopic_completeness_k,
                spectroscopic_completeness_m0,
                early_detection_fast_days,
                rate_dedup_window_days: rate_dedup_window_days.unwrap_or(2.0 / 24.0),
                stack_windows_s: stack_windows_s.unwrap_or_default(),
                noiseless,
            },
        }
    }

    /// Whether sky-flux Gaussian noise is disabled (deterministic noiseless evaluation).
    #[getter]
    fn noiseless(&self) -> bool {
        self.inner.noiseless
    }

    fn __repr__(&self) -> String {
        format!(
            "DetectionCriteria(min_detections={}, min_bands={}, min_per_band={}, max_timespan_days={}, rolling_window_days={:?}, snr_threshold={})",
            self.inner.min_detections,
            self.inner.min_bands,
            self.inner.min_per_band,
            self.inner.max_timespan_days,
            self.inner.rolling_window_days,
            self.inner.snr_threshold,
        )
    }
}

/// Summary of detection outcomes for a single simulated transient.
#[pyclass]
#[pyo3(name = "DetectionResult")]
pub struct PyDetectionResult {
    /// Whether the transient passed all configured detection and post-detection cuts.
    #[pyo3(get)]
    pub detected: bool,
    /// Total number of visits passing the secondary SNR threshold.
    #[pyo3(get)]
    pub n_detections: usize,
    /// Number of visits passing the primary SNR threshold.
    #[pyo3(get)]
    pub n_detections_primary: usize,
    /// Number of distinct photometric bands with at least one qualifying detection.
    #[pyo3(get)]
    pub n_bands_detected: usize,
    /// MJD of the earliest qualifying detection, or None if undetected.
    #[pyo3(get)]
    pub first_detection_mjd: Option<f64>,
    /// MJD of the latest qualifying detection, or None if undetected.
    #[pyo3(get)]
    pub last_detection_mjd: Option<f64>,
    /// Map of band name to number of detections in that band.
    #[pyo3(get)]
    pub detections_per_band: HashMap<String, usize>,
    /// MJD of the brightest qualifying detection, or None if undetected.
    #[pyo3(get)]
    pub peak_mjd: Option<f64>,
    /// Observed apparent AB magnitude at ``peak_mjd``, or None if undetected.
    #[pyo3(get)]
    pub peak_mag: Option<f64>,
    /// Number of qualifying detections strictly before ``peak_mjd``.
    #[pyo3(get)]
    pub n_pre_peak: usize,
    /// Number of qualifying detections strictly after ``peak_mjd``.
    #[pyo3(get)]
    pub n_post_peak: usize,
    /// Earliest detected observer-frame phase relative to explosion (days), if known.
    #[pyo3(get)]
    pub phase_min_days: Option<f64>,
    /// Latest detected observer-frame phase relative to explosion (days), if known.
    #[pyo3(get)]
    pub phase_max_days: Option<f64>,
}

#[pymethods]
impl PyDetectionResult {
    fn __repr__(&self) -> String {
        format!(
            "DetectionResult(detected={}, n_det={}, n_bands={}, peak_mag={}, pre/post={}/{})",
            self.detected, self.n_detections, self.n_bands_detected,
            self.peak_mag.map_or("None".to_string(), |m| format!("{:.1}", m)),
            self.n_pre_peak, self.n_post_peak,
        )
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDetectionCriteria>()?;
    m.add_class::<PyDetectionResult>()?;
    Ok(())
}
