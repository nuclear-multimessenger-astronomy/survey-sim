use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::lightcurve::{LightcurveEvaluation, LightcurveModel};
use crate::survey::{SurveyObservation, SurveyStore};
use crate::types::{SkyCoord, TransientInstance, TransientType};

/// Criteria for determining whether a transient is detected.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetectionCriteria {
    /// Minimum total detections above threshold.
    pub min_detections: usize,
    /// Minimum number of bands with at least one detection.
    pub min_bands: usize,
    /// Minimum detections required in any single band.
    pub min_per_band: usize,
    /// Maximum timespan in days for required detections.
    pub max_timespan_days: f64,
    /// Optional sliding window in days to select the best contiguous subset of detections.
    #[serde(default)]
    pub rolling_window_days: Option<f64>,
    /// Primary SNR threshold (default 5.0, matching five_sigma_depth).
    /// At least `min_detections_primary` observations must exceed this.
    pub snr_threshold: f64,
    /// Secondary (looser) SNR threshold for additional detections.
    /// Defaults to same as `snr_threshold`. Set lower (e.g., 3.0) for
    /// two-tier detection (e.g., ZTFReST: one at 5σ, one at 3σ).
    pub snr_threshold_secondary: f64,
    /// Minimum detections at the primary (stricter) SNR threshold. Default: 1.
    pub min_detections_primary: usize,
    /// Minimum time separation in hours between first and last detection.
    /// Default: 0.0 (no requirement). ZTFReST uses 3.0 hours.
    pub min_time_separation_hours: f64,
    /// If true, require the source to be a "fast transient" based on rise/decay rates.
    /// A source qualifies if any band shows rising faster than `min_rise_rate` mag/day
    /// or fading faster than `min_fade_rate` mag/day (boom algorithm).
    pub require_fast_transient: bool,
    /// Minimum rise rate in mag/day (absolute value). Rising = brightening = negative slope.
    /// Default: 1.0 mag/day.
    pub min_rise_rate: f64,
    /// Minimum fade rate in mag/day (positive slope). Default: 0.3 mag/day.
    pub min_fade_rate: f64,
    /// Minimum detections before peak brightness. Default: 0 (no requirement).
    /// DR2-style cuts typically require >=1 pre-peak detection.
    pub min_pre_peak_detections: usize,
    /// Minimum detections after peak brightness. Default: 0.
    pub min_post_peak_detections: usize,
    /// Minimum phase range in days (last - first detection relative to peak).
    /// Default: 0.0. DR2 requires coverage from roughly -10 to +40 days.
    pub min_phase_range_days: f64,
    /// Minimum absolute galactic latitude |b| in degrees. Default: 0.0.
    /// Set to e.g. 7.0 to exclude the galactic plane (ZTF avoids |b| < 7°).
    /// This is checked against the transient sky position, not the observations.
    pub min_galactic_lat: f64,
    /// Spectroscopic completeness logistic steepness. Default: 0.0 (disabled).
    /// When > 0, applies a magnitude-dependent classification probability:
    ///   P(classified) = 1 / (1 + exp(k * (peak_mag - m0)))
    /// Fitted to ZTF BTS (Perley 2020): k≈2.4, m0≈19.5–19.9.
    /// k=2.378, m0=19.9 reproduces DR2 SN Ia counts within ~2%.
    pub spectroscopic_completeness_k: f64,
    /// Spectroscopic completeness logistic midpoint magnitude. Default: 19.46.
    pub spectroscopic_completeness_m0: f64,
    /// If the first detection occurs within this many days of the transient
    /// explosion time, automatically pass the fast-transient criterion.
    /// This accounts for models (e.g. Bu2026) that don't cover early times:
    /// a source that appears from nothing is intrinsically fast.
    /// Default: 0.0 (disabled). Set to e.g. 0.25 for Bu2026 (model starts at 0.2d).
    /// Requires that the pipeline passes explosion_mjd context to the detection.
    pub early_detection_fast_days: f64,
    /// Window in days for deduplicating same-epoch observations before computing
    /// rise/fade rates. Observations within this window in the same band are
    /// collapsed to the brightest. Default: 0.5 days (nightly dedup, appropriate
    /// for ZTF/Rubin). Set to 0.0 to disable dedup (appropriate for Argus, which
    /// has meaningful intra-night evolution at 15-min cadence).
    pub rate_dedup_window_days: f64,
    /// Stacking windows (seconds) for flux-averaging detection.
    ///
    /// When non-empty, raw observations are grouped into time bins of each
    /// window size. Within each bin, the model fluxes are averaged and the
    /// stacked noise is reduced by sqrt(N). A detection counts if the
    /// stacked flux exceeds the stacked noise threshold. This properly
    /// handles fast transients (GRB afterglows) whose brightness changes
    /// within a single stack window.
    ///
    /// Example: `vec![900.0, 3600.0, 86400.0]` for 15-min, 1-hr, 1-day.
    #[serde(default)]
    pub stack_windows_s: Vec<f64>,
    /// Disable linear sky-flux Gaussian noise injection during simulation detection
    /// and photometry generation (default: `false`, enabling realistic `sigma_f = f_5sigma / 5`
    /// sky noise per Feindt et al. 2019 `simsurvey` / `skysurvey`).
    #[serde(default)]
    pub noiseless: bool,
}

impl Default for DetectionCriteria {
    fn default() -> Self {
        Self {
            min_detections: 2,
            min_bands: 1,
            min_per_band: 1,
            max_timespan_days: 30.0,
            rolling_window_days: None,
            snr_threshold: 5.0,
            snr_threshold_secondary: 5.0,
            min_detections_primary: 1,
            min_time_separation_hours: 0.0,
            require_fast_transient: false,
            min_rise_rate: 1.0,
            min_fade_rate: 0.3,
            min_pre_peak_detections: 0,
            min_post_peak_detections: 0,
            min_phase_range_days: 0.0,
            min_galactic_lat: 0.0,
            spectroscopic_completeness_k: 0.0,
            spectroscopic_completeness_m0: 19.46,
            early_detection_fast_days: 0.0,
            rate_dedup_window_days: 2.0 / 24.0,
            stack_windows_s: Vec::new(),
            noiseless: false,
        }
    }
}

impl DetectionCriteria {
    /// Construct ZTFReST-style detection criteria (Andreoni & Coughlin 2021).
    ///
    /// - At least 2 detections total (one at 5σ, one at 3σ)
    /// - Minimum 3 hour separation between detections
    /// - Fade rate > 0.3 mag/day in any band
    /// - Max timespan 14 days (kilonova duration)
    pub fn ztfrest() -> Self {
        Self {
            min_detections: 2,
            min_bands: 1,
            min_per_band: 1,
            max_timespan_days: 14.0,
            rolling_window_days: None,
            snr_threshold: 5.0,
            snr_threshold_secondary: 3.0,
            min_detections_primary: 1,
            min_time_separation_hours: 3.0,
            require_fast_transient: true,
            min_rise_rate: 1.0,
            min_fade_rate: 0.3,
            min_pre_peak_detections: 0,
            min_post_peak_detections: 0,
            min_phase_range_days: 0.0,
            min_galactic_lat: 0.0,
            spectroscopic_completeness_k: 0.0,
            spectroscopic_completeness_m0: 19.46,
            early_detection_fast_days: 0.0,
            rate_dedup_window_days: 2.0 / 24.0,
            stack_windows_s: Vec::new(),
            noiseless: false,
        }
    }
}

/// Rise/decay rate properties for a single band segment, following boom's WLS approach.
#[derive(Clone, Debug)]
pub struct BandRateResult {
    /// Linear rate in mag/day (negative = brightening, positive = fading).
    pub rate: f64,
    /// Uncertainty on the rate.
    pub rate_error: f64,
    /// Number of data points used.
    pub n_points: usize,
    /// Time span of the segment in days.
    pub dt: f64,
}

/// Weighted least squares fit for mag = a*t + b, centered for numerical stability.
/// Ported from boom's `weighted_least_squares_centered`.
///
/// Returns the slope (rate in mag/day) and its uncertainty.
fn weighted_least_squares(times: &[f64], mags: &[f64], mag_errs: &[f64]) -> Option<BandRateResult> {
    let n = times.len();
    if n < 2 || mags.len() != n || mag_errs.len() != n {
        return None;
    }

    let mut sum_w = 0.0;
    let mut sum_wt = 0.0;
    let mut sum_wm = 0.0;

    for i in 0..n {
        if mag_errs[i] <= 0.0 || !mag_errs[i].is_finite() {
            return None;
        }
        let w = 1.0 / (mag_errs[i] * mag_errs[i]);
        if !w.is_finite() {
            return None;
        }
        sum_w += w;
        sum_wt += w * times[i];
        sum_wm += w * mags[i];
    }

    let t_mean = sum_wt / sum_w;
    let m_mean = sum_wm / sum_w;

    let mut stt = 0.0;
    let mut stm = 0.0;

    for i in 0..n {
        let w = 1.0 / (mag_errs[i] * mag_errs[i]);
        let dt = times[i] - t_mean;
        let dm = mags[i] - m_mean;
        stt += w * dt * dt;
        stm += w * dt * dm;
    }

    if stt.abs() < 1e-10 {
        return None;
    }

    let rate = stm / stt;
    let rate_error = (1.0 / stt).sqrt();

    Some(BandRateResult {
        rate,
        rate_error,
        n_points: n,
        dt: times[n - 1] - times[0],
    })
}

/// Compute rise and fade rates for a single band from detected observations.
///
/// Splits at peak (minimum magnitude), fits WLS to each segment.
/// With only 2 points total, one segment gets both points and computes a rate.
/// No noise check is applied — in simulation the magnitudes are known, and
/// rate thresholds handle the filtering.
fn compute_band_rates(
    times: &[f64],
    mags: &[f64],
    mag_errs: &[f64],
) -> (Option<BandRateResult>, Option<BandRateResult>) {
    if times.len() < 2 {
        return (None, None);
    }

    // Find peak index (minimum magnitude = brightest).
    let peak_idx = mags
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Split: before = [0..=peak], after = [peak..end].
    let rising = if peak_idx > 0 {
        let seg_t: Vec<f64> = times[..=peak_idx].iter().map(|t| t - times[0]).collect();
        let seg_m = &mags[..=peak_idx];
        let seg_e = &mag_errs[..=peak_idx];
        let dt = seg_t.last().unwrap() - seg_t[0];
        if dt > 0.01 {
            weighted_least_squares(&seg_t, &seg_m.to_vec(), &seg_e.to_vec())
        } else {
            None
        }
    } else {
        None
    };

    let fading = if peak_idx < times.len() - 1 {
        let seg_t: Vec<f64> = times[peak_idx..].iter().map(|t| t - times[peak_idx]).collect();
        let seg_m = &mags[peak_idx..];
        let seg_e = &mag_errs[peak_idx..];
        let dt = seg_t.last().unwrap() - seg_t[0];
        if dt > 0.01 {
            weighted_least_squares(&seg_t, &seg_m.to_vec(), &seg_e.to_vec())
        } else {
            None
        }
    } else {
        None
    };

    (rising, fading)
}

/// Compute signal-to-noise ratio (SNR) from apparent magnitude and 5-sigma limiting depth.
///
/// SNR = 5 * 10^(0.4 * (five_sigma_depth - apparent_mag))
#[inline]
pub fn snr_from_depth(apparent_mag: f64, five_sigma_depth: f64) -> f64 {
    5.0 * 10_f64.powf(0.4 * (five_sigma_depth - apparent_mag))
}

/// Estimate magnitude error from SNR.
///
/// sigma_mag = 1.0857362 / SNR  (where 1.0857362 = 2.5 / ln(10))
#[inline]
pub fn mag_error_from_snr(snr: f64) -> f64 {
    if snr > 0.0 {
        1.0857362 / snr
    } else {
        99.0
    }
}

/// Estimate magnitude error from apparent magnitude and five-sigma depth.
///
/// At the 5-sigma limit, SNR=5, so sigma_mag = 1.0857/5 ≈ 0.217.
/// SNR scales as 10^(0.4*(depth - mag)), so:
///   sigma_mag = 1.0857362 / (5 * 10^(0.4*(depth - mag)))
pub fn mag_error_from_depth(apparent_mag: f64, five_sigma_depth: f64) -> f64 {
    mag_error_from_snr(snr_from_depth(apparent_mag, five_sigma_depth))
}

/// Result of detection evaluation for a single transient.
#[derive(Clone, Debug)]
pub struct DetectionResult {
    /// Whether the transient passed all detection criteria.
    pub detected: bool,
    /// Total number of individual detections (above secondary SNR threshold).
    pub n_detections: usize,
    /// Number of detections above the primary (stricter) SNR threshold.
    pub n_detections_primary: usize,
    /// Number of bands with at least one detection.
    pub n_bands_detected: usize,
    /// MJD of first detection (if any).
    pub first_detection_mjd: Option<f64>,
    /// MJD of last detection (if any).
    pub last_detection_mjd: Option<f64>,
    /// Detections per band.
    pub detections_per_band: HashMap<String, usize>,
    /// Best (steepest) rise rate across all bands in mag/day (negative = brightening).
    pub best_rise_rate: Option<f64>,
    /// Best (steepest) fade rate across all bands in mag/day (positive = fading).
    pub best_fade_rate: Option<f64>,
    /// Whether the source qualifies as a fast transient.
    pub is_fast_transient: bool,
    /// MJD of peak brightness (minimum apparent magnitude across all detected bands).
    pub peak_mjd: Option<f64>,
    /// Peak apparent magnitude (brightest detection).
    pub peak_mag: Option<f64>,
    /// Number of detections before peak brightness.
    pub n_pre_peak: usize,
    /// Number of detections after peak brightness.
    pub n_post_peak: usize,
    /// Phase of earliest detection relative to peak (days, negative = before peak).
    pub phase_min_days: Option<f64>,
    /// Phase of latest detection relative to peak (days, positive = after peak).
    pub phase_max_days: Option<f64>,
}

impl DetectionResult {
    /// Construct a default non-detection result.
    pub fn non_detected() -> Self {
        Self {
            detected: false,
            n_detections: 0,
            n_detections_primary: 0,
            n_bands_detected: 0,
            first_detection_mjd: None,
            last_detection_mjd: None,
            detections_per_band: HashMap::new(),
            best_rise_rate: None,
            best_fade_rate: None,
            is_fast_transient: false,
            peak_mjd: None,
            peak_mag: None,
            n_pre_peak: 0,
            n_post_peak: 0,
            phase_min_days: None,
            phase_max_days: None,
        }
    }
}

/// Deterministic order-independent per-transient noise seed derived from `(pipeline_seed, pop_idx, inst_idx)`
/// via SplitMix64 mixing (invariant under Rayon thread scheduling and detectability pruning).
#[inline]
pub fn instance_noise_seed(pipeline_seed: u64, pop_idx: usize, inst_idx: usize) -> u64 {
    let mut z = pipeline_seed
        .wrapping_add((pop_idx as u64).wrapping_mul(0x9E3779B97F4A7C15))
        .wrapping_add((inst_idx as u64).wrapping_mul(0xBF58476D1CE4E5B9))
        .wrapping_add(0x94D049BB133111EB);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[inline]
fn uniform01_from_seed(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    let bits = z ^ (z >> 31);
    ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Apply pipeline-level Galactic latitude (`min_galactic_lat`) and seeded logistic
/// spectroscopic completeness (`spectroscopic_completeness_k`, Perley et al. 2020) cuts.
pub fn apply_post_detection_cuts(
    result: &mut DetectionResult,
    coord: &SkyCoord,
    criteria: &DetectionCriteria,
    sample_seed: u64,
) {
    if !result.detected {
        return;
    }
    if criteria.min_galactic_lat > 0.0 && coord.galactic_lat().abs() < criteria.min_galactic_lat {
        result.detected = false;
        return;
    }
    if criteria.spectroscopic_completeness_k > 0.0 {
        if let Some(peak) = result.peak_mag {
            let p = 1.0
                / (1.0
                    + (criteria.spectroscopic_completeness_k
                        * (peak - criteria.spectroscopic_completeness_m0))
                        .exp());
            let u = uniform01_from_seed(sample_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
            if u > p {
                result.detected = false;
            }
        }
    }
}

/// Single observed photometric point produced during detection evaluation, pairing noisy
/// observed magnitude/uncertainty with the underlying post-extinction noiseless model magnitude.
#[derive(Clone, Debug)]
pub struct PhotometryMeasurement {
    /// Modified Julian Date (MJD) of the observation (or weighted mid-time of a stacked bin).
    pub mjd: f64,
    /// Noisy observed AB magnitude inferred from linear flux density (`23.9 - 2.5 log10(F_uJy)`).
    pub observed_mag: f64,
    /// Photometric magnitude uncertainty `1.0857 / SNR` in AB magnitudes.
    pub mag_err: f64,
    /// Noiseless post-extinction model apparent AB magnitude (`99.0` for inactive/zero-flux stacked bins).
    pub model_mag: f64,
    /// Photometric band identifier.
    pub band: String,
    /// Whether this measurement passed the detection SNR threshold.
    pub is_detected: bool,
}

#[inline]
fn sample_standard_normal(rng: &mut impl rand::Rng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-12);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Conservative zero-false-negative detectability gate check.
pub fn is_potentially_detectable(
    instance: &TransientInstance,
    obs_indices: &[usize],
    survey: &SurveyStore,
    criteria: &DetectionCriteria,
) -> bool {
    is_potentially_detectable_with_window(instance, obs_indices, survey, criteria, None, None)
}

/// Model-aware zero-false-negative detectability gate check.
///
/// Counts post-explosion visits (`obs.mjd >= instance.t_exp`), queries position-dependent
/// exposure depth via `survey.depth_at(oi, &instance.coord)`, asks `LightcurveModel::peak_abs_mag_bound`
/// for a strict physical brightness ceiling (so `Fiesta*`, `MetzgerKN`, and `BlastwaveModel` never
/// clip events via `instance.peak_abs_mag < -5.0`), and includes both a `~5σ` upward sky-noise
/// scatter margin and dynamic `1.25 log10(n_post)` stacking boost when stacking is active.
pub fn is_potentially_detectable_with_model(
    instance: &TransientInstance,
    obs_indices: &[usize],
    survey: &SurveyStore,
    criteria: &DetectionCriteria,
    model: Option<&dyn LightcurveModel>,
) -> bool {
    is_potentially_detectable_with_window(instance, obs_indices, survey, criteria, model, None)
}

/// Model-aware detectability gate honoring an optional explicit pipeline `time_window_days` override.
pub fn is_potentially_detectable_with_window(
    instance: &TransientInstance,
    obs_indices: &[usize],
    survey: &SurveyStore,
    criteria: &DetectionCriteria,
    model: Option<&dyn LightcurveModel>,
    time_window_days: Option<f64>,
) -> bool {
    // Apply Galactic latitude cut before model evaluation: applies identically post-detection
    // and never touches the per-instance deterministic sky-noise RNG seed.
    if criteria.min_galactic_lat > 0.0
        && instance.coord.galactic_lat().abs() < criteria.min_galactic_lat
    {
        return false;
    }

    let z_pos = instance.z.max(0.0);
    let stacked = !criteria.stack_windows_s.is_empty();
    let (t_lo, t_hi) = if !stacked {
        if let Some(m) = model {
            let phase_hi = match time_window_days {
                Some(w) if w.is_finite() && w > 0.0 => w.max(m.max_phase_days_for_instance(instance)),
                _ => m.max_phase_days_for_instance(instance),
            };
            (
                instance.t_exp + m.min_phase_days().max(0.0) * (1.0 + z_pos),
                instance.t_exp + phase_hi * (1.0 + z_pos) + 1e-5,
            )
        } else {
            (instance.t_exp, f64::INFINITY)
        }
    } else {
        (instance.t_exp, f64::INFINITY)
    };

    // Intern up to 16 distinct band names on the stack without allocating Strings.
    let mut band_names: [&str; 16] = [""; 16];
    let mut n_interned_bands: usize = 0;
    let mut active_visits: Vec<(f64, u8)> = Vec::new();

    let mut n_post = 0usize;
    let mut deepest_post_obs = f64::NEG_INFINITY;
    for &oi in obs_indices {
        let obs = survey.get(oi);
        if obs.mjd >= t_lo && obs.mjd <= t_hi {
            let d = survey.depth_at(oi, &instance.coord);
            if d.is_finite() && d > 0.0 {
                n_post += 1;
                if d > deepest_post_obs {
                    deepest_post_obs = d;
                }
                let bname = obs.band.0.as_str();
                let mut bid = 15usize;
                let mut found = false;
                for (k, existing) in band_names.iter().enumerate().take(n_interned_bands) {
                    if *existing == bname {
                        bid = k;
                        found = true;
                        break;
                    }
                }
                if !found {
                    if n_interned_bands < 15 {
                        bid = n_interned_bands;
                        band_names[n_interned_bands] = bname;
                        n_interned_bands += 1;
                    } else {
                        bid = 15;
                        n_interned_bands = 16;
                    }
                }
                active_visits.push((obs.mjd, bid as u8));
            }
        }
    }

    if n_post < criteria.min_detections {
        return false;
    }

    if criteria.min_detections > 0
        && criteria.min_bands > 0
        && n_interned_bands < 16
        && n_interned_bands < criteria.min_bands
    {
        return false;
    }

    // Check unstacked structural criteria across every possible contiguous time window.
    if !stacked && criteria.min_detections > 0 && !active_visits.is_empty() {
        active_visits.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut win_cap = if criteria.max_timespan_days.is_finite() && criteria.max_timespan_days >= 0.0
        {
            criteria.max_timespan_days
        } else {
            f64::INFINITY
        };
        if let Some(rw) = criteria.rolling_window_days {
            if rw > 0.0 {
                win_cap = win_cap.min(rw);
            }
        }

        let need_min_sep = criteria.min_time_separation_hours > 0.0;
        let slope_enabled = criteria.min_rise_rate > 0.0 || criteria.min_fade_rate > 0.0;
        let dedup = criteria.rate_dedup_window_days.max(0.0);

        let mut window_possible = false;
        let mut b = 0usize;
        for a in 0..active_visits.len() {
            if win_cap.is_finite() {
                let end_lim = active_visits[a].0 + win_cap + 1e-6;
                while b < active_visits.len() && active_visits[b].0 <= end_lim {
                    b += 1;
                }
            } else {
                b = active_visits.len();
            }

            if b - a < criteria.min_detections {
                continue;
            }
            if need_min_sep
                && (active_visits[b - 1].0 - active_visits[a].0) * 24.0 + 1e-6
                    < criteria.min_time_separation_hours
            {
                continue;
            }

            let mut counts = [0usize; 16];
            let mut first_t = [f64::INFINITY; 16];
            let mut last_t = [f64::NEG_INFINITY; 16];
            for &(t, bid_u8) in &active_visits[a..b] {
                let bi = bid_u8 as usize;
                counts[bi] += 1;
                if t < first_t[bi] {
                    first_t[bi] = t;
                }
                if t > last_t[bi] {
                    last_t[bi] = t;
                }
            }

            let distinct_bands = counts.iter().take(n_interned_bands).filter(|&&c| c > 0).count();
            if n_interned_bands < 16 && distinct_bands < criteria.min_bands {
                continue;
            }
            let max_per_band = counts.iter().take(n_interned_bands).copied().max().unwrap_or(0);
            if max_per_band < criteria.min_per_band {
                continue;
            }

            if criteria.require_fast_transient {
                let early_ok = criteria.early_detection_fast_days > 0.0
                    && (active_visits[a].0 - instance.t_exp)
                        < criteria.early_detection_fast_days + 1e-6;
                let band_pair_ok = slope_enabled
                    && (0..n_interned_bands)
                        .any(|bi| counts[bi] >= 2 && (last_t[bi] - first_t[bi]) + 1e-6 >= dedup);
                if !(early_ok || band_pair_ok) {
                    continue;
                }
            }

            window_possible = true;
            break;
        }

        if !window_possible {
            return false;
        }
    }

    let survey_nominal_depth: f64 = survey.nominal_depth();

    let effective_depth = if deepest_post_obs > 0.0 && deepest_post_obs.is_finite() {
        deepest_post_obs
    } else if survey_nominal_depth > 0.0 && survey_nominal_depth.is_finite() {
        survey_nominal_depth
    } else {
        return true;
    };

    let snr_sec: f64 = if criteria.snr_threshold_secondary > 0.0 {
        criteria.snr_threshold.min(criteria.snr_threshold_secondary)
    } else {
        criteria.snr_threshold
    };
    // Allow up to a +5-sigma upward Gaussian sky-flux fluctuation toward threshold
    // (floor at 0.20 sigma_f -> +3.5 mag margin below 5-sigma depth).
    let snr_min_true = if criteria.noiseless {
        snr_sec.max(0.20)
    } else {
        (snr_sec - 5.0).max(0.20)
    };
    let snr_margin = 2.5 * (5.0_f64 / snr_min_true).log10();
    let stack_margin = if !criteria.stack_windows_s.is_empty() {
        1.25 * (n_post as f64).max(1.0).log10()
    } else {
        0.0
    };
    let det_limit = effective_depth + snr_margin + stack_margin;

    let m_peak_bound = if let Some(m) = model {
        m.peak_abs_mag_bound(instance)
    } else {
        let ceiling = match instance.transient_type {
            TransientType::Kilonova => -19.0,
            TransientType::SupernovaIa => -22.5,
            TransientType::SupernovaII
            | TransientType::SupernovaIbc
            | TransientType::SupernovaIIb
            | TransientType::SupernovaIax => -22.5,
            TransientType::Tde => -24.5,
            TransientType::Fbot => -23.5,
            TransientType::Afterglow => -38.0,
            TransientType::ShockedCocoon => -22.5,
            TransientType::CsmInteraction => -24.0,
            TransientType::Custom => -25.0,
        };
        let bound = if instance.peak_abs_mag < -5.0 {
            (instance.peak_abs_mag - 1.0).min(ceiling)
        } else {
            ceiling
        };
        bound - 7.5 * (1.0 + instance.z.max(0.0)).log10()
    };

    let dist_mod = if instance.d_l > 0.0 {
        let d_l_pc = instance.d_l * 1e6;
        5.0 * (d_l_pc / 10.0).log10()
    } else {
        0.0
    };

    let m_brightest = m_peak_bound + dist_mod;
    m_brightest <= det_limit
}

/// Exact-seed zero-false-negative Filter 2 for unstacked runs.
///
/// Uses the candidate's actual `noise_seed` Gaussian sky-noise prefix (`<= k_post` draws),
/// a strict physical absolute-magnitude lower bound, and `survey.min_mw_av_factor()`.
/// Bypasses pruning when stacking is enabled or extinction (`host_extinction_av` / `mw_extinction_av`) is negative.
pub fn is_detectable_for_noise_seed(
    instance: &TransientInstance,
    obs_indices: &[usize],
    survey: &SurveyStore,
    criteria: &DetectionCriteria,
    abs_mag_lower_bound: f64,
    noise_seed: u64,
) -> bool {
    use rand::SeedableRng;

    if !criteria.stack_windows_s.is_empty()
        || instance.host_extinction_av < 0.0
        || instance.mw_extinction_av < 0.0
    {
        return true;
    }
    let need_total = criteria.min_detections;
    let need_prim = criteria.min_detections_primary;
    if need_total == 0 && need_prim == 0 {
        return true;
    }

    let mut k_post = 0usize;
    let mut deepest_post = f64::NEG_INFINITY;
    for &oi in obs_indices {
        let obs = survey.get(oi);
        if obs.mjd >= instance.t_exp {
            let d = survey.depth_at(oi, &instance.coord);
            if d.is_finite() && d > 0.0 {
                k_post += 1;
                if d > deepest_post {
                    deepest_post = d;
                }
            }
        }
    }

    if k_post < need_total.max(need_prim) || !(deepest_post > 0.0 && deepest_post.is_finite()) {
        return false;
    }

    // Track top m order statistics (up to 8) of the noise draws; any active subset of
    // length <= k_post has its j-th highest draw bounded above by the global j-th highest.
    let m_max = need_total.max(need_prim).min(8);
    let mut top = [f64::NEG_INFINITY; 8];
    if criteria.noiseless {
        top[..m_max].fill(0.0);
    } else {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(noise_seed);
        for _ in 0..k_post {
            let g = sample_standard_normal(&mut rng);
            if g > top[m_max - 1] {
                top[m_max - 1] = g;
                for j in (1..m_max).rev() {
                    if top[j] > top[j - 1] {
                        top.swap(j, j - 1);
                    } else {
                        break;
                    }
                }
            }
        }
    }

    let snr_sec = if criteria.snr_threshold_secondary > 0.0 {
        criteria.snr_threshold.min(criteria.snr_threshold_secondary)
    } else {
        criteria.snr_threshold
    };

    let mut req = f64::NEG_INFINITY;
    if need_total >= 1 && need_total <= m_max {
        req = req.max(snr_sec - top[need_total - 1]);
    } else if need_total >= 1 {
        req = req.max(snr_sec - top[m_max - 1]);
    }
    if need_prim >= 1 && need_prim <= m_max {
        req = req.max(criteria.snr_threshold - top[need_prim - 1]);
    } else if need_prim >= 1 {
        req = req.max(criteria.snr_threshold - top[m_max - 1]);
    }

    // Noise alone reaches threshold; cannot prune without risking a false negative.
    if !(req > 1e-9) {
        return true;
    }

    let det_limit = deepest_post + 2.5 * (5.0 / (req - 1e-9)).log10() + 1e-6;
    let dist_mod = if instance.d_l > 0.0 {
        5.0 * (instance.d_l * 1e5).log10()
    } else {
        0.0
    };
    let min_mw_ext = instance.mw_extinction_av.max(0.0) * survey.min_mw_av_factor();
    abs_mag_lower_bound + dist_mod + min_mw_ext <= det_limit
}

/// Evaluate detection for a transient given its lightcurve and overlapping observations.
///
/// For each observation, checks if `apparent_mag < five_sigma_depth`.
/// Then applies the detection criteria (min detections, min bands, timespan, etc.).
/// If `require_fast_transient` is set, computes rise/decay rates per band using
/// boom-style weighted least squares and checks thresholds.
pub fn evaluate_detection(
    evaluation: &LightcurveEvaluation,
    observations: &[&SurveyObservation],
    criteria: &DetectionCriteria,
) -> DetectionResult {
    evaluate_detection_with_t0(evaluation, observations, criteria, None)
}

/// Like evaluate_detection but accepts an optional explosion MJD for
/// early-detection fast-transient override.
pub fn evaluate_detection_with_t0(
    evaluation: &LightcurveEvaluation,
    observations: &[&SurveyObservation],
    criteria: &DetectionCriteria,
    explosion_mjd: Option<f64>,
) -> DetectionResult {
    evaluate_detection_seeded_with_photometry(
        evaluation,
        observations,
        None,
        criteria,
        explosion_mjd,
        None,
        false,
    )
    .0
}

/// Evaluate detection with optional position-dependent depths (`depths_override`, e.g. from
/// `SurveyStore::depth_at`) and seeded linear sky-flux Gaussian noise (`sigma_f = f_5sigma / 5`
/// per `simsurvey` Feindt et al. 2019 / `skysurvey`) applied BEFORE `5σ/3σ` SNR thresholding
/// and WLS rise/fade fitting, returning `(DetectionResult, photometry, non_detections)`.
pub fn evaluate_detection_seeded_with_photometry(
    evaluation: &LightcurveEvaluation,
    observations: &[&SurveyObservation],
    depths_override: Option<&[f64]>,
    criteria: &DetectionCriteria,
    explosion_mjd: Option<f64>,
    noise_seed: Option<u64>,
    save_sub_threshold: bool,
) -> (
    DetectionResult,
    Vec<PhotometryMeasurement>,
    Vec<(f64, f64, String)>,
) {
    evaluate_detection_pipeline(
        evaluation,
        observations,
        depths_override,
        criteria,
        explosion_mjd,
        noise_seed,
        save_sub_threshold,
        true,
    )
}

/// Core pipeline detection evaluator. Set `collect_undetected_non_det = false` to skip
/// materializing `non_detections` Strings for rejected sources when `save_sub_threshold` is false.
pub fn evaluate_detection_pipeline(
    evaluation: &LightcurveEvaluation,
    observations: &[&SurveyObservation],
    depths_override: Option<&[f64]>,
    criteria: &DetectionCriteria,
    explosion_mjd: Option<f64>,
    noise_seed: Option<u64>,
    save_sub_threshold: bool,
    collect_undetected_non_det: bool,
) -> (
    DetectionResult,
    Vec<PhotometryMeasurement>,
    Vec<(f64, f64, String)>,
) {
    use rand::SeedableRng;

    let mut raw_detections: Vec<DetectionPoint> = Vec::new();
    let mut raw_photometry: Vec<PhotometryMeasurement> = Vec::new();

    let mut rng_opt = if !criteria.noiseless {
        noise_seed.map(rand::rngs::SmallRng::seed_from_u64)
    } else {
        None
    };

    let snr_thresh_primary = criteria.snr_threshold;
    let snr_thresh_secondary = if criteria.snr_threshold_secondary > 0.0 {
        criteria.snr_threshold.min(criteria.snr_threshold_secondary)
    } else {
        criteria.snr_threshold
    };

    // Identify bands that carry at least one active model prediction (< 90 mag) only when stacking is enabled.
    let active_bands: HashSet<&str> = if !criteria.stack_windows_s.is_empty() {
        evaluation
            .apparent_mags
            .iter()
            .filter(|(_, mags)| mags.iter().any(|&m| m.is_finite() && m < 90.0))
            .map(|(b, _)| b.as_str())
            .collect()
    } else {
        HashSet::new()
    };

    // Pass 1: Sample per-observation (f_obs_ujy, sigma_f_ujy, depth, model_mag, f_true_ujy, is_active)
    // on active post-explosion visits first (preserving identical RNG draw sequence when unstacked).
    // Pre-explosion visits (`obs.mjd < t0`) are strictly excluded and recorded in `non_detections`.
    #[derive(Clone, Copy)]
    struct VisitFlux {
        f_obs: f64,
        f_true: f64,
        sigma_f: f64,
        depth: f64,
        model_mag: f64,
        is_active: bool,
    }

    let mut visit_fluxes: Vec<Option<VisitFlux>> = vec![None; observations.len()];
    let mut inactive_post_indices: Vec<(usize, f64)> = Vec::new();

    for (i, obs) in observations.iter().enumerate() {
        let depth = depths_override
            .and_then(|d| d.get(i).copied())
            .unwrap_or(obs.five_sigma_depth);
        if !depth.is_finite() || depth <= 0.0 {
            continue;
        }
        let band_name = &obs.band.0;
        if let Some(t0) = explosion_mjd {
            if obs.mjd < t0 {
                continue;
            }
        }
        let Some(model_mag) = evaluation
            .apparent_mags
            .get(band_name)
            .and_then(|mags| mags.get(i).copied())
        else {
            continue;
        };
        if !model_mag.is_finite() || model_mag >= 90.0 {
            if !criteria.stack_windows_s.is_empty() && active_bands.contains(band_name.as_str()) {
                inactive_post_indices.push((i, depth));
            }
            continue;
        }

        let f_true = 10.0_f64.powf(-0.4 * (model_mag - 23.9));
        let sigma_f = 0.2 * 10.0_f64.powf(-0.4 * (depth - 23.9));
        let f_obs = if let Some(ref mut rng) = rng_opt {
            f_true + sigma_f * sample_standard_normal(rng)
        } else {
            f_true
        };
        visit_fluxes[i] = Some(VisitFlux {
            f_obs,
            f_true,
            sigma_f,
            depth,
            model_mag,
            is_active: true,
        });
    }

    // Pass 1b: When stacking is configured, populate post-explosion zero-flux frames in modeled bands
    // so short flashes inside a longer co-add bin are physically diluted by all post-explosion frames in that bin.
    for (i, depth) in inactive_post_indices {
        let sigma_f = 0.2 * 10.0_f64.powf(-0.4 * (depth - 23.9));
        let f_obs = if let Some(ref mut rng) = rng_opt {
            sigma_f * sample_standard_normal(rng)
        } else {
            0.0
        };
        visit_fluxes[i] = Some(VisitFlux {
            f_obs,
            f_true: 0.0,
            sigma_f,
            depth,
            model_mag: 99.0,
            is_active: false,
        });
    }

    // ── Timescale 0: Per-observation (raw/unstacked) evaluation ──
    for (i, obs) in observations.iter().enumerate() {
        let Some(vf) = visit_fluxes[i] else {
            continue;
        };
        if !vf.is_active {
            continue;
        }
        let band_name = &obs.band.0;
        let snr = if vf.sigma_f > 0.0 { vf.f_obs / vf.sigma_f } else { 0.0 };

        if snr >= snr_thresh_secondary && vf.f_obs > 0.0 {
            let obs_mag = 23.9 - 2.5 * vf.f_obs.log10();
            let is_primary = snr >= snr_thresh_primary;
            let mag_err = mag_error_from_snr(snr);

            raw_detections.push(DetectionPoint {
                mjd: obs.mjd,
                band: band_name.clone(),
                mag: obs_mag,
                mag_err,
                is_primary,
            });
            raw_photometry.push(PhotometryMeasurement {
                mjd: obs.mjd,
                observed_mag: obs_mag,
                mag_err,
                model_mag: vf.model_mag,
                band: band_name.clone(),
                is_detected: true,
            });
        } else {
            if save_sub_threshold && vf.f_obs > 0.0 && snr > 0.0 {
                let obs_mag = 23.9 - 2.5 * vf.f_obs.log10();
                if (0.0..=30.0).contains(&obs_mag) {
                    let mag_err = mag_error_from_snr(snr);
                    raw_photometry.push(PhotometryMeasurement {
                        mjd: obs.mjd,
                        observed_mag: obs_mag,
                        mag_err,
                        model_mag: vf.model_mag,
                        band: band_name.clone(),
                        is_detected: false,
                    });
                }
            }
        }
    }

    let mut best_result =
        evaluate_points_with_rolling_window(&raw_detections, criteria, explosion_mjd);
    let mut best_photometry = raw_photometry;

    // ── Independent per-timescale flux-stacking evaluations ──
    // Each window in `criteria.stack_windows_s` is evaluated as an independent detection stream
    // on post-explosion visits (`obs.mjd >= t0`), preventing artificial multi-window + raw
    // concatenation double-counting of identical photons.
    if !criteria.stack_windows_s.is_empty() {
        let seconds_per_day = 86400.0;

        // Pre-group post-explosion visit indices per band sorted by MJD (BTreeMap for deterministic band order).
        let mut band_post_indices: std::collections::BTreeMap<String, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (i, obs) in observations.iter().enumerate() {
            if visit_fluxes[i].is_some() {
                band_post_indices
                    .entry(obs.band.0.clone())
                    .or_default()
                    .push(i);
            }
        }
        for indices in band_post_indices.values_mut() {
            indices.sort_by(|&a, &b| {
                observations[a]
                    .mjd
                    .partial_cmp(&observations[b].mjd)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        for &window_s in &criteria.stack_windows_s {
            if !window_s.is_finite() || window_s <= 0.0 {
                continue;
            }
            let window_days = window_s / seconds_per_day;
            let mut win_detections: Vec<DetectionPoint> = Vec::new();
            let mut win_photometry: Vec<PhotometryMeasurement> = Vec::new();

            for (band_name, sorted_indices) in &band_post_indices {
                if sorted_indices.is_empty() {
                    continue;
                }

                // Sequential binning starting at the first post-explosion visit in each sequence.
                let mut bin_start = observations[sorted_indices[0]].mjd;
                let mut current_bin: Vec<usize> = vec![sorted_indices[0]];
                let mut bins: Vec<Vec<usize>> = Vec::new();

                for &idx in &sorted_indices[1..] {
                    if observations[idx].mjd - bin_start < window_days {
                        current_bin.push(idx);
                    } else {
                        bins.push(std::mem::take(&mut current_bin));
                        bin_start = observations[idx].mjd;
                        current_bin.push(idx);
                    }
                }
                bins.push(current_bin);

                for entries in &bins {
                    if entries.is_empty() {
                        continue;
                    }
                    // Skip pure empty-sky bins where the model is inactive on every frame.
                    if !entries
                        .iter()
                        .any(|&idx| visit_fluxes[idx].map_or(false, |vf| vf.is_active))
                    {
                        continue;
                    }

                    let n_in_bin = entries.len() as f64;
                    let mut sum_f_obs = 0.0;
                    let mut sum_f_true = 0.0;
                    let mut sum_var = 0.0;
                    let mut mjd_sum = 0.0;

                    for &idx in entries {
                        if let Some(vf) = visit_fluxes[idx] {
                            sum_f_obs += vf.f_obs;
                            sum_f_true += vf.f_true;
                            sum_var += vf.sigma_f * vf.sigma_f;
                            mjd_sum += observations[idx].mjd;
                        }
                    }

                    let mean_flux = sum_f_obs / n_in_bin;
                    let mean_true_flux = sum_f_true / n_in_bin;
                    let sigma_mean = sum_var.sqrt() / n_in_bin;
                    let stacked_snr = if sigma_mean > 0.0 {
                        mean_flux / sigma_mean
                    } else {
                        0.0
                    };
                    let mjd_mid = mjd_sum / n_in_bin;
                    let stacked_model_mag = if mean_true_flux > 0.0 {
                        23.9 - 2.5 * mean_true_flux.log10()
                    } else {
                        99.0
                    };

                    if mean_flux > 0.0 && stacked_snr >= snr_thresh_secondary {
                        let stacked_mag = 23.9 - 2.5 * mean_flux.log10();
                        let is_primary = stacked_snr >= snr_thresh_primary;
                        let mag_err = mag_error_from_snr(stacked_snr);

                        win_detections.push(DetectionPoint {
                            mjd: mjd_mid,
                            band: band_name.clone(),
                            mag: stacked_mag,
                            mag_err,
                            is_primary,
                        });
                        win_photometry.push(PhotometryMeasurement {
                            mjd: mjd_mid,
                            observed_mag: stacked_mag,
                            mag_err,
                            model_mag: stacked_model_mag,
                            band: band_name.clone(),
                            is_detected: true,
                        });
                    } else if save_sub_threshold && mean_flux > 0.0 && stacked_snr > 0.0 {
                        let stacked_mag = 23.9 - 2.5 * mean_flux.log10();
                        if (0.0..=30.0).contains(&stacked_mag) {
                            let mag_err = mag_error_from_snr(stacked_snr);
                            win_photometry.push(PhotometryMeasurement {
                                mjd: mjd_mid,
                                observed_mag: stacked_mag,
                                mag_err,
                                model_mag: stacked_model_mag,
                                band: band_name.clone(),
                                is_detected: false,
                            });
                        }
                    }
                }
            }

            let cand_result =
                evaluate_points_with_rolling_window(&win_detections, criteria, explosion_mjd);
            if is_better_result(&cand_result, &best_result) {
                win_photometry.sort_by(|a, b| {
                    a.mjd
                        .total_cmp(&b.mjd)
                        .then_with(|| a.band.cmp(&b.band))
                });
                best_result = cand_result;
                best_photometry = win_photometry;
            }
        }
    }

    let non_detections = if best_result.detected || save_sub_threshold || collect_undetected_non_det {
        let mut nd = Vec::new();
        for (i, obs) in observations.iter().enumerate() {
            if !visit_fluxes[i].map_or(false, |vf| vf.is_active) {
                let depth = depths_override
                    .and_then(|d| d.get(i).copied())
                    .unwrap_or(obs.five_sigma_depth);
                if depth.is_finite() && depth > 0.0 {
                    nd.push((obs.mjd, depth, obs.band.0.clone()));
                }
            }
        }
        for (i, obs) in observations.iter().enumerate() {
            if let Some(vf) = visit_fluxes[i] {
                if vf.is_active {
                    let snr = if vf.sigma_f > 0.0 { vf.f_obs / vf.sigma_f } else { 0.0 };
                    if !(snr >= snr_thresh_secondary && vf.f_obs > 0.0) {
                        nd.push((obs.mjd, vf.depth, obs.band.0.clone()));
                    }
                }
            }
        }
        nd
    } else {
        Vec::new()
    };

    (best_result, best_photometry, non_detections)
}

fn evaluate_points_with_rolling_window(
    pts: &[DetectionPoint],
    criteria: &DetectionCriteria,
    explosion_mjd: Option<f64>,
) -> DetectionResult {
    if pts.is_empty() {
        return DetectionResult::non_detected();
    }
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| {
        a.mjd
            .total_cmp(&b.mjd)
            .then_with(|| a.band.cmp(&b.band))
    });

    if let Some(rw_days) = criteria.rolling_window_days {
        if rw_days > 0.0 && sorted.len() > 1 {
            let mut best_result: Option<DetectionResult> = None;
            for i in 0..sorted.len() {
                let t_end = sorted[i].mjd + rw_days + 1e-7;
                let j = sorted[i..].partition_point(|p| p.mjd <= t_end) + i;
                let cand = evaluate_detection_slice(&sorted[i..j], criteria, explosion_mjd);
                match &best_result {
                    Some(curr) => {
                        if is_better_result(&cand, curr) {
                            best_result = Some(cand);
                        }
                    }
                    None => {
                        best_result = Some(cand);
                    }
                }
            }
            return best_result.unwrap();
        }
    }

    evaluate_detection_slice(&sorted, criteria, explosion_mjd)
}

#[derive(Clone, Debug)]
struct DetectionPoint {
    mjd: f64,
    band: String,
    mag: f64,
    mag_err: f64,
    is_primary: bool,
}

fn is_better_result(cand: &DetectionResult, current: &DetectionResult) -> bool {
    if cand.detected != current.detected {
        return cand.detected;
    }
    if cand.n_detections != current.n_detections {
        return cand.n_detections > current.n_detections;
    }
    if cand.n_detections_primary != current.n_detections_primary {
        return cand.n_detections_primary > current.n_detections_primary;
    }
    if cand.n_bands_detected != current.n_bands_detected {
        return cand.n_bands_detected > current.n_bands_detected;
    }
    match (cand.first_detection_mjd, current.first_detection_mjd) {
        (Some(ca), Some(cu)) => ca < cu,
        (Some(_), None) => true,
        _ => false,
    }
}

fn evaluate_detection_slice(
    pts: &[DetectionPoint],
    criteria: &DetectionCriteria,
    explosion_mjd: Option<f64>,
) -> DetectionResult {
    let n_detections = pts.len();
    let n_detections_primary = pts.iter().filter(|p| p.is_primary).count();
    let mut bands_detected = HashSet::new();
    let mut detections_per_band: HashMap<String, usize> = HashMap::new();

    // Collect per-band detected photometry for rate computation.
    // Each entry: (time, mag, mag_err) sorted by time within band.
    let mut band_photometry: HashMap<String, Vec<(f64, f64, f64)>> = HashMap::new();

    // Find peak (brightest detection) across all bands in this window.
    let mut peak_mjd: Option<f64> = None;
    let mut peak_mag: Option<f64> = None;

    for p in pts {
        bands_detected.insert(p.band.clone());
        *detections_per_band.entry(p.band.clone()).or_insert(0) += 1;
        band_photometry
            .entry(p.band.clone())
            .or_default()
            .push((p.mjd, p.mag, p.mag_err));

        match peak_mag {
            Some(prev) if p.mag < prev => {
                peak_mag = Some(p.mag);
                peak_mjd = Some(p.mjd);
            }
            None => {
                peak_mag = Some(p.mag);
                peak_mjd = Some(p.mjd);
            }
            _ => {}
        }
    }

    let first_detection_mjd = pts.first().map(|p| p.mjd);
    let last_detection_mjd = pts.last().map(|p| p.mjd);

    // Count pre/post peak detections and phase range from the evaluated window's detections.
    let mut n_pre_peak = 0usize;
    let mut n_post_peak = 0usize;
    let mut phase_min_days: Option<f64> = None;
    let mut phase_max_days: Option<f64> = None;

    if let Some(pk_mjd) = peak_mjd {
        for p in pts {
            let phase = p.mjd - pk_mjd;
            if phase < -0.01 {
                n_pre_peak += 1;
            } else if phase > 0.01 {
                n_post_peak += 1;
            }
            phase_min_days = Some(match phase_min_days {
                Some(prev) => prev.min(phase),
                None => phase,
            });
            phase_max_days = Some(match phase_max_days {
                Some(prev) => prev.max(phase),
                None => phase,
            });
        }
    }

    // Compute rise/decay rates per band (boom algorithm).
    let mut best_rise_rate: Option<f64> = None;
    let mut best_fade_rate: Option<f64> = None;

    for (_band, mut phot) in band_photometry {
        // Sort by time.
        phot.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // Bin nearby observations (within rate_dedup_window_days), averaging
        // fluxes within each bin. Set to 0.0 to disable (e.g. for Argus
        // intra-night rates). Uses sequential binning: a new bin starts when
        // the gap to the bin start exceeds the window.
        let dedup_window = criteria.rate_dedup_window_days;
        if dedup_window > 0.0 && phot.len() > 1 {
            let mut binned: Vec<(f64, f64, f64)> = Vec::new();
            let mut bin_start = phot[0].0;
            let mut bin_times = vec![phot[0].0];
            let mut bin_fluxes = vec![10.0_f64.powf(-0.4 * phot[0].1)];
            let mut bin_errs = vec![phot[0].2];

            for p in phot.iter().skip(1) {
                if p.0 - bin_start < dedup_window {
                    bin_times.push(p.0);
                    bin_fluxes.push(10.0_f64.powf(-0.4 * p.1));
                    bin_errs.push(p.2);
                } else {
                    // Finalise previous bin: mean time, mean flux → mag, mean error / sqrt(N)
                    let n = bin_fluxes.len() as f64;
                    let mean_t: f64 = bin_times.iter().sum::<f64>() / n;
                    let mean_flux: f64 = bin_fluxes.iter().sum::<f64>() / n;
                    let mean_mag = -2.5 * mean_flux.log10();
                    let mean_err: f64 =
                        (bin_errs.iter().map(|e| e * e).sum::<f64>() / n).sqrt() / n.sqrt();
                    binned.push((mean_t, mean_mag, mean_err));

                    // Start new bin
                    bin_start = p.0;
                    bin_times = vec![p.0];
                    bin_fluxes = vec![10.0_f64.powf(-0.4 * p.1)];
                    bin_errs = vec![p.2];
                }
            }
            // Finalise last bin
            let n = bin_fluxes.len() as f64;
            let mean_t: f64 = bin_times.iter().sum::<f64>() / n;
            let mean_flux: f64 = bin_fluxes.iter().sum::<f64>() / n;
            let mean_mag = -2.5 * mean_flux.log10();
            let mean_err: f64 =
                (bin_errs.iter().map(|e| e * e).sum::<f64>() / n).sqrt() / n.sqrt();
            binned.push((mean_t, mean_mag, mean_err));

            phot = binned;
        }

        if phot.len() < 2 {
            continue;
        }

        let times: Vec<f64> = phot.iter().map(|p| p.0).collect();
        let mags: Vec<f64> = phot.iter().map(|p| p.1).collect();
        let errs: Vec<f64> = phot.iter().map(|p| p.2).collect();

        let (rising, fading) = compute_band_rates(&times, &mags, &errs);

        if let Some(ref r) = rising {
            // Rising = negative rate (brightening). We want the most negative.
            match best_rise_rate {
                Some(prev) if r.rate < prev => best_rise_rate = Some(r.rate),
                None => best_rise_rate = Some(r.rate),
                _ => {}
            }
        }
        if let Some(ref f_rate) = fading {
            // Fading = positive rate. We want the largest positive.
            match best_fade_rate {
                Some(prev) if f_rate.rate > prev => best_fade_rate = Some(f_rate.rate),
                None => best_fade_rate = Some(f_rate.rate),
                _ => {}
            }
        }
    }

    // Check fast transient criterion (<= 0.0 threshold disables that branch cleanly).
    let is_fast = {
        let rising_fast = if criteria.min_rise_rate > 0.0 {
            best_rise_rate
                .map(|r| r < 0.0 && (-r) >= criteria.min_rise_rate)
                .unwrap_or(false)
        } else {
            false
        };
        let fading_fast = if criteria.min_fade_rate > 0.0 {
            best_fade_rate
                .map(|r| r >= criteria.min_fade_rate)
                .unwrap_or(false)
        } else {
            false
        };
        // Early-detection override: if any detection is within early_detection_fast_days
        // of the explosion, the source appeared from nothing and is inherently fast.
        let early_fast = if criteria.early_detection_fast_days > 0.0 {
            if let Some(t_exp) = explosion_mjd {
                first_detection_mjd
                    .map(|t| (t - t_exp) < criteria.early_detection_fast_days)
                    .unwrap_or(false)
            } else {
                false
            }
        } else {
            false
        };
        rising_fast || fading_fast || early_fast
    };

    // Check timespan constraint.
    let timespan_ok = match (first_detection_mjd, last_detection_mjd) {
        (Some(first), Some(last)) => (last - first) <= criteria.max_timespan_days,
        _ => true, // No detections or single detection — timespan is trivially satisfied.
    };

    // Check minimum time separation between first and last detection.
    let time_separation_ok = if criteria.min_time_separation_hours > 0.0 {
        match (first_detection_mjd, last_detection_mjd) {
            (Some(first), Some(last)) => {
                (last - first) * 24.0 >= criteria.min_time_separation_hours
            }
            _ => false,
        }
    } else {
        true
    };

    // Check min_per_band: at least one band must have >= min_per_band detections.
    let per_band_ok = detections_per_band
        .values()
        .any(|&count| count >= criteria.min_per_band);

    // Check primary SNR tier.
    let primary_ok = n_detections_primary >= criteria.min_detections_primary;

    // Phase coverage check.
    let phase_range = match (phase_min_days, phase_max_days) {
        (Some(mn), Some(mx)) => mx - mn,
        _ => 0.0,
    };
    let phase_range_ok = phase_range >= criteria.min_phase_range_days;
    let pre_peak_ok = n_pre_peak >= criteria.min_pre_peak_detections;
    let post_peak_ok = n_post_peak >= criteria.min_post_peak_detections;

    let mut detected = n_detections >= criteria.min_detections
        && bands_detected.len() >= criteria.min_bands
        && (criteria.min_per_band == 0 || per_band_ok)
        && timespan_ok
        && time_separation_ok
        && primary_ok
        && pre_peak_ok
        && post_peak_ok
        && phase_range_ok;

    // Apply fast transient requirement.
    if criteria.require_fast_transient && detected {
        detected = is_fast;
    }

    DetectionResult {
        detected,
        n_detections,
        n_detections_primary,
        n_bands_detected: bands_detected.len(),
        first_detection_mjd,
        last_detection_mjd,
        detections_per_band,
        best_rise_rate,
        best_fade_rate,
        is_fast_transient: is_fast,
        peak_mjd,
        peak_mag,
        n_pre_peak,
        n_post_peak,
        phase_min_days,
        phase_max_days,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Band;

    fn make_obs(mjd: f64, band: &str, depth: f64) -> SurveyObservation {
        SurveyObservation {
            obs_id: 0,
            coord: SkyCoord::new(0.0, 0.0),
            mjd,
            band: Band::new(band),
            five_sigma_depth: depth,
            seeing_fwhm: 1.0,
            exposure_time: 30.0,
            airmass: 1.0,
            sky_brightness: 21.0,
            night: 0,
        }
    }

    #[test]
    fn test_bright_transient_detected() {
        let obs = vec![
            make_obs(60000.0, "g", 25.0),
            make_obs(60001.0, "r", 24.5),
        ];
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();

        // Each band's mag array is indexed by observation index.
        // Obs 0 is g-band, obs 1 is r-band.
        let mut mags = HashMap::new();
        mags.insert("g".to_string(), vec![22.0, 99.0]); // obs 0: detected, obs 1: N/A
        mags.insert("r".to_string(), vec![99.0, 23.0]); // obs 0: N/A, obs 1: detected

        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd: vec![60000.0, 60001.0],
        };

        let criteria = DetectionCriteria {
            min_detections: 2,
            min_bands: 1,
            ..Default::default()
        };

        let result = evaluate_detection(&eval, &obs_refs, &criteria);
        assert!(result.detected);
        assert_eq!(result.n_detections, 2);
        assert_eq!(result.n_bands_detected, 2);
    }

    #[test]
    fn test_fast_transient_rate_detection() {
        // Simulate a kilonova: brightens 2 mag over 1 day, then fades 0.5 mag/day.
        // 5 observations over 5 days in g-band.
        let obs = vec![
            make_obs(60000.0, "g", 25.0), // pre-peak: mag 23.0
            make_obs(60001.0, "g", 25.0), // peak: mag 21.0
            make_obs(60002.0, "g", 25.0), // +1d: mag 21.5
            make_obs(60003.0, "g", 25.0), // +2d: mag 22.0
            make_obs(60004.0, "g", 25.0), // +3d: mag 22.5
        ];
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();

        let mut mags = HashMap::new();
        // Mag array indexed by observation index, all in g-band.
        mags.insert(
            "g".to_string(),
            vec![23.0, 21.0, 21.5, 22.0, 22.5],
        );

        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd: vec![60000.0, 60001.0, 60002.0, 60003.0, 60004.0],
        };

        // With fast transient requirement.
        let criteria = DetectionCriteria {
            require_fast_transient: true,
            ..Default::default()
        };

        let result = evaluate_detection(&eval, &obs_refs, &criteria);
        assert!(result.detected, "Expected detection with fast transient");
        assert!(result.is_fast_transient);
        // Rise rate should be ~-2 mag/day, fade rate should be ~0.5 mag/day.
        assert!(
            result.best_rise_rate.unwrap().abs() > 1.0,
            "Rise rate {:?} should exceed 1 mag/day",
            result.best_rise_rate
        );
        assert!(
            result.best_fade_rate.unwrap() > 0.3,
            "Fade rate {:?} should exceed 0.3 mag/day",
            result.best_fade_rate
        );
    }

    #[test]
    fn test_slow_transient_rejected_by_rate() {
        // A slow transient: changes 0.1 mag over 10 days.
        let obs: Vec<_> = (0..10)
            .map(|i| make_obs(60000.0 + i as f64, "r", 25.0))
            .collect();
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();

        let mut mags = HashMap::new();
        let slow_mags: Vec<f64> = (0..10).map(|i| 22.0 - 0.01 * i as f64).collect();
        mags.insert("r".to_string(), slow_mags);

        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd: (0..10).map(|i| 60000.0 + i as f64).collect(),
        };

        let criteria = DetectionCriteria {
            require_fast_transient: true,
            ..Default::default()
        };

        let result = evaluate_detection(&eval, &obs_refs, &criteria);
        assert!(!result.is_fast_transient);
        assert!(!result.detected, "Slow transient should be rejected");
    }

    #[test]
    fn test_faint_transient_not_detected() {
        let obs = vec![
            make_obs(60000.0, "g", 25.0),
            make_obs(60001.0, "r", 24.5),
        ];
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();

        let mut mags = HashMap::new();
        mags.insert("g".to_string(), vec![26.0, 99.0]); // fainter than 25.0
        mags.insert("r".to_string(), vec![99.0, 25.0]); // fainter than 24.5

        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd: vec![60000.0, 60001.0],
        };

        let criteria = DetectionCriteria::default();
        let result = evaluate_detection(&eval, &obs_refs, &criteria);
        assert!(!result.detected);
        assert_eq!(result.n_detections, 0);
    }

    #[test]
    fn test_rolling_window_selects_valid_over_larger_invalid_window() {
        // Window 1: 4 detections at MJD 60000..60003, all in 'g'-band.
        // Window 2: 3 detections at MJD 60050..60052, across 'g' and 'r' bands.
        let mut obs = Vec::new();
        for day in 0..4 {
            obs.push(make_obs(60000.0 + day as f64, "g", 25.0));
        }
        obs.push(make_obs(60050.0, "g", 25.0));
        obs.push(make_obs(60051.0, "r", 25.0));
        obs.push(make_obs(60052.0, "r", 25.0));

        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();

        let mut g_mags = vec![99.0; 7];
        let mut r_mags = vec![99.0; 7];
        // Window 1 (indices 0..4): all 'g' detected
        for i in 0..4 {
            g_mags[i] = 22.0;
        }
        // Window 2 (indices 4..7):
        g_mags[4] = 22.0; // obs 4 (60050.0)
        r_mags[5] = 22.0; // obs 5 (60051.0)
        r_mags[6] = 22.0; // obs 6 (60052.0)

        let mut mags = HashMap::new();
        mags.insert("g".to_string(), g_mags);
        mags.insert("r".to_string(), r_mags);

        let times_mjd: Vec<f64> = obs.iter().map(|o| o.mjd).collect();
        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd,
        };

        let criteria = DetectionCriteria {
            min_detections: 3,
            min_bands: 2,
            rolling_window_days: Some(5.0),
            ..Default::default()
        };

        let result = evaluate_detection(&eval, &obs_refs, &criteria);
        // Window 1 has 4 detections but only 1 band -> fails min_bands: 2.
        // Window 2 has 3 detections in 2 bands -> satisfies all criteria.
        // The evaluation must evaluate each window and select Window 2!
        assert!(result.detected, "Candidate window meeting criteria should be selected");
        assert_eq!(result.n_detections, 3);
        assert_eq!(result.n_bands_detected, 2);
        assert_eq!(result.first_detection_mjd, Some(60050.0));
    }

    #[test]
    fn test_rolling_window_peak_and_phase_use_selected_window() {
        // Earlier outlier detection at MJD 60000.0 with mag 15.0 (peak globally).
        // Later window at MJD 60050..60052 with mag 21.0, 19.0 (window peak), 20.0.
        let obs = vec![
            make_obs(60000.0, "g", 25.0),
            make_obs(60050.0, "g", 25.0),
            make_obs(60051.0, "g", 25.0),
            make_obs(60052.0, "g", 25.0),
        ];
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();

        let mut mags = HashMap::new();
        mags.insert("g".to_string(), vec![15.0, 21.0, 19.0, 20.0]);

        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd: vec![60000.0, 60050.0, 60051.0, 60052.0],
        };

        let criteria = DetectionCriteria {
            min_detections: 3,
            rolling_window_days: Some(5.0),
            ..Default::default()
        };

        let result = evaluate_detection(&eval, &obs_refs, &criteria);
        assert!(result.detected);
        assert_eq!(result.n_detections, 3);
        // Peak, pre/post-peak, and phase coverage must be evaluated strictly from the selected window!
        assert_eq!(result.peak_mag, Some(19.0));
        assert_eq!(result.peak_mjd, Some(60051.0));
        assert_eq!(result.n_pre_peak, 1);  // obs at 60050.0
        assert_eq!(result.n_post_peak, 1); // obs at 60052.0
        assert_eq!(result.phase_min_days, Some(-1.0));
        assert_eq!(result.phase_max_days, Some(1.0));
    }

    #[test]
    fn test_rolling_window_pre_peak_criteria_selection() {
        // Window 1: MJD 60000..60004: 5 detections all after peak (peak at 60000.0).
        // Window 2: MJD 60050..60053: 4 detections with peak at 60052.0 (2 pre-peak).
        let obs = vec![
            make_obs(60000.0, "g", 25.0),
            make_obs(60001.0, "g", 25.0),
            make_obs(60002.0, "g", 25.0),
            make_obs(60003.0, "g", 25.0),
            make_obs(60004.0, "g", 25.0),
            make_obs(60050.0, "g", 25.0),
            make_obs(60051.0, "g", 25.0),
            make_obs(60052.0, "g", 25.0),
            make_obs(60053.0, "g", 25.0),
        ];
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();

        let mut mags = HashMap::new();
        // Window 1: mag 18.0 (peak), 19.0, 20.0, 21.0, 22.0 -> 0 pre-peak
        // Window 2: mag 21.0, 20.0, 18.0 (peak at 60052), 19.0 -> 2 pre-peak
        mags.insert(
            "g".to_string(),
            vec![18.0, 19.0, 20.0, 21.0, 22.0, 21.0, 20.0, 18.0, 19.0],
        );

        let times_mjd: Vec<f64> = obs.iter().map(|o| o.mjd).collect();
        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd,
        };

        let criteria = DetectionCriteria {
            min_detections: 3,
            min_pre_peak_detections: 1,
            rolling_window_days: Some(5.0),
            ..Default::default()
        };

        let result = evaluate_detection(&eval, &obs_refs, &criteria);
        // Window 1 has 5 detections but fails min_pre_peak_detections: 1.
        // Window 2 has 4 detections and 2 pre-peak detections, satisfying the criteria.
        assert!(result.detected);
        assert_eq!(result.n_detections, 4);
        assert_eq!(result.first_detection_mjd, Some(60050.0));
        assert_eq!(result.n_pre_peak, 2);
    }

    #[test]
    fn test_zero_rise_or_fade_rate_disables_branch_cleanly() {
        // Rising by 0.02 mag/day pre-peak (slow!), then fading by 0.45 mag/day post-peak.
        let obs: Vec<_> = (0..5)
            .map(|i| make_obs(60000.0 + i as f64, "g", 25.0))
            .collect();
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();
        let mut mags = HashMap::new();
        mags.insert("g".to_string(), vec![20.04, 20.02, 20.00, 20.45, 20.90]);
        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd: (0..5).map(|i| 60000.0 + i as f64).collect(),
        };

        // Disable fade check (min_fade_rate = 0.0) and require fast rise (min_rise_rate = 0.5): must REJECT!
        let rise_only = DetectionCriteria {
            require_fast_transient: true,
            min_rise_rate: 0.5,
            min_fade_rate: 0.0,
            ..Default::default()
        };
        let r1 = evaluate_detection(&eval, &obs_refs, &rise_only);
        assert!(!r1.detected, "Disabling fade check must not accept slow rise");

        // Disable rise check (min_rise_rate = 0.0) and require fade >= 0.3: must ACCEPT!
        let fade_only = DetectionCriteria {
            require_fast_transient: true,
            min_rise_rate: 0.0,
            min_fade_rate: 0.3,
            ..Default::default()
        };
        let r2 = evaluate_detection(&eval, &obs_refs, &fade_only);
        assert!(r2.detected, "Fade-only fast check should accept 0.45 mag/day fade");
    }

    #[test]
    fn test_seeded_linear_sky_flux_noise_at_5sigma_limit() {
        // At m_true == five_sigma_depth (24.0), true SNR == 5.0, so Gaussian sky-flux noise
        // N(0, f_5sigma / 5) scatters above 5-sigma ~50% of the time (vs 100% when noiseless=true).
        let obs = vec![make_obs(60001.0, "r", 24.0)];
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();
        let mut mags = HashMap::new();
        mags.insert("r".to_string(), vec![24.0]);
        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd: vec![60001.0],
        };

        let noisy_criteria = DetectionCriteria {
            min_detections: 1,
            min_bands: 1,
            min_per_band: 1,
            snr_threshold: 5.0,
            noiseless: false,
            ..Default::default()
        };
        let mut n_pass = 0usize;
        for s in 0..400u64 {
            let seed = instance_noise_seed(42, 0, s as usize);
            let (res, _, _) = evaluate_detection_seeded_with_photometry(
                &eval,
                &obs_refs,
                None,
                &noisy_criteria,
                Some(60000.0),
                Some(seed),
                false,
            );
            if res.detected {
                n_pass += 1;
            }
        }
        let frac = n_pass as f64 / 400.0;
        assert!(
            frac > 0.38 && frac < 0.62,
            "At m_true == m_5sigma, detection fraction should be ~0.50, got {frac:.3}"
        );

        let noiseless_criteria = DetectionCriteria {
            noiseless: true,
            ..noisy_criteria
        };
        let (res_nl, _, _) = evaluate_detection_seeded_with_photometry(
            &eval,
            &obs_refs,
            None,
            &noiseless_criteria,
            Some(60000.0),
            Some(12345),
            false,
        );
        assert!(res_nl.detected);
    }

    #[test]
    fn test_is_potentially_detectable_zero_false_negative_high_z_rj_and_early_grb() {
        use crate::lightcurve::python_model::PythonModelStub;
        use crate::survey::SurveyStore;
        use crate::types::{SkyCoord, TransientInstance, TransientType};

        let store = SurveyStore::new(
            vec![
                make_obs(60001.0, "g", 24.5),
                make_obs(60001.2, "r", 24.5),
            ],
            64,
        );
        let noiseless_crit = DetectionCriteria {
            min_detections: 2,
            min_bands: 1,
            min_per_band: 1,
            snr_threshold: 5.0,
            snr_threshold_secondary: 5.0,
            noiseless: true,
            ..Default::default()
        };

        // 1. Bright early on-axis GRB flash (M ~ -36.5 at z = 2.0, d_L = 15800 Mpc -> mu = 45.99,
        //    m_app ~ 9.5 - 22 mag <= 24.5) with placeholder peak_abs_mag = 0.0 on a non-parametric model.
        let grb = TransientInstance {
            coord: SkyCoord::new(0.0, 0.0),
            z: 2.0,
            d_l: 15800.0,
            t_exp: 60000.5,
            peak_abs_mag: 0.0,
            transient_type: TransientType::Afterglow,
            mw_extinction_av: 0.0,
            host_extinction_av: 0.0,
            model_params: HashMap::new(),
        };
        assert!(is_potentially_detectable_with_model(
            &grb,
            &[0, 1],
            &store,
            &noiseless_crit,
            Some(&PythonModelStub),
        ));

        // 2. High-z (z = 2.0, mu = 45.99) hot Rayleigh-Jeans TDE (M_rest = -24.2, K_RJ ~ -3.4 mag ->
        //    m_app ~ 45.99 - 24.2 - 3.4 = 18.4 <= 24.5; previously -24.5 - 2.5*log10(3) + 45.99 = 20.3,
        //    and at d_L = 42000 Mpc [z = 4.5, mu = 48.12] -24.5 - 7.5*log10(5.5) + 48.12 = 18.07 <= 24.5
        //    whereas bolometric -24.5 - 2.5*log10(5.5) + 48.12 = 21.77, or at depth 21.0 bolometric pruned!).
        let shallow_store = SurveyStore::new(
            vec![
                make_obs(60001.0, "g", 21.0),
                make_obs(60001.2, "r", 21.0),
            ],
            64,
        );
        let hot_tde = TransientInstance {
            coord: SkyCoord::new(0.0, 0.0),
            z: 4.5,
            d_l: 42000.0,
            t_exp: 60000.5,
            peak_abs_mag: 0.0,
            transient_type: TransientType::Tde,
            mw_extinction_av: 0.0,
            host_extinction_av: 0.0,
            model_params: HashMap::new(),
        };
        assert!(is_potentially_detectable_with_model(
            &hot_tde,
            &[0, 1],
            &shallow_store,
            &noiseless_crit,
            Some(&PythonModelStub),
        ));

        // 3. Explicit time_window_days override > model.max_phase_days() (100 d) must not prune.
        let late_store = SurveyStore::new(
            vec![
                make_obs(60150.0, "g", 24.5),
                make_obs(60155.0, "r", 24.5),
            ],
            64,
        );
        let late_inst = TransientInstance {
            coord: SkyCoord::new(0.0, 0.0),
            z: 0.05,
            d_l: 220.0,
            t_exp: 60000.0,
            peak_abs_mag: -19.0,
            transient_type: TransientType::Custom,
            mw_extinction_av: 0.0,
            host_extinction_av: 0.0,
            model_params: HashMap::new(),
        };
        assert!(!is_potentially_detectable_with_window(
            &late_inst,
            &[0, 1],
            &late_store,
            &noiseless_crit,
            Some(&PythonModelStub),
            None,
        ));
        assert!(is_potentially_detectable_with_window(
            &late_inst,
            &[0, 1],
            &late_store,
            &noiseless_crit,
            Some(&PythonModelStub),
            Some(200.0),
        ));
    }

    #[test]
    fn test_stacked_photometry_chronological_and_deterministic() {
        // Interleaved multi-band observations in reverse alphabetical order ("r", "i", "g")
        // where each single frame is below SNR < 3.0 (depth 20.0, mag 20.6 -> SNR ~ 2.88)
        // so only 4-frame daily stacking reaches SNR >= 5.0 (SNR ~ 5.76).
        // Day 0 has identical mean MJD (60000.25) across "r" and "g" to test equal-MJD tie-breaking.
        let mjds_bands = [
            (60000.10, "r"),
            (60000.10, "g"),
            (60000.20, "r"),
            (60000.20, "g"),
            (60000.30, "r"),
            (60000.30, "g"),
            (60000.40, "r"),
            (60000.40, "g"),
            (60001.10, "i"),
            (60001.20, "i"),
            (60001.30, "i"),
            (60001.40, "i"),
        ];
        let obs: Vec<SurveyObservation> = mjds_bands
            .iter()
            .enumerate()
            .map(|(k, &(mjd, band))| {
                let mut o = make_obs(mjd, band, 20.0);
                o.obs_id = k as u64;
                o
            })
            .collect();
        let obs_refs: Vec<&SurveyObservation> = obs.iter().collect();

        let mut mags = HashMap::new();
        for band in ["g", "r", "i"] {
            mags.insert(
                band.to_string(),
                obs.iter()
                    .map(|o| if o.band.0 == band { 20.6 } else { 99.0 })
                    .collect::<Vec<f64>>(),
            );
        }
        let eval = LightcurveEvaluation {
            apparent_mags: mags,
            times_mjd: obs.iter().map(|o| o.mjd).collect(),
        };
        let criteria = DetectionCriteria {
            snr_threshold: 5.0,
            snr_threshold_secondary: 3.0,
            min_detections: 2,
            min_bands: 2,
            noiseless: true,
            stack_windows_s: vec![86400.0],
            ..Default::default()
        };

        let (res1, phot1, non_det1) = evaluate_detection_seeded_with_photometry(
            &eval,
            &obs_refs,
            None,
            &criteria,
            Some(59999.0),
            Some(12345),
            false,
        );
        let (res2, phot2, non_det2) = evaluate_detection_seeded_with_photometry(
            &eval,
            &obs_refs,
            None,
            &criteria,
            Some(59999.0),
            Some(12345),
            false,
        );
        assert!(res1.detected);
        assert_eq!(phot1.len(), 3);
        assert_eq!(res1.n_detections, res2.n_detections);
        assert_eq!(non_det1, non_det2);

        // Chronological order with deterministic alphabetical band tie-breaking at MJD 60000.25.
        assert_eq!(phot1[0].band, "g");
        assert_eq!(phot1[1].band, "r");
        assert_eq!(phot1[2].band, "i");
        assert!((phot1[0].mjd - 60000.25).abs() < 1e-9);
        assert!((phot1[1].mjd - 60000.25).abs() < 1e-9);
        assert!((phot1[2].mjd - 60001.25).abs() < 1e-9);
        for w in phot1.windows(2) {
            assert!(w[0].mjd <= w[1].mjd);
        }
        for (a, b) in phot1.iter().zip(phot2.iter()) {
            assert_eq!(a.band, b.band);
            assert_eq!(a.mjd, b.mjd);
            assert_eq!(a.observed_mag, b.observed_mag);
            assert_eq!(a.mag_err, b.mag_err);
        }
    }
}
