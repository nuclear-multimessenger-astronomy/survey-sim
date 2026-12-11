//! Semi-analytical TDE rate forecast following Karmen et al. (2026, arXiv:2602.04947).
//!
//! Computes annual TDE detection rates for survey configurations by integrating:
//!
//! Γ_TDE = ∫₀^{z_Ly} ε(z) F(z) N_BH(z) R₀(z,λ) O(z) dz
//!
//! where R₀ uses the Yao+2023 g-band luminosity function, N_BH is the SMBH mass
//! function evolution, F(z) captures galaxy-scale enhancements, O(z) is dust
//! obscuration, and ε(z) is the survey efficiency.

use crate::instrument::BandConfig;
use crate::lightcurve::kcorrection::{BlackbodySed, TopHatFilter, k_correction_cross_band};
use crate::types::Cosmology;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Uniform};

// ============================================================================
// Luminosity Function (Yao+2023)
// ============================================================================

/// Broken power-law TDE g-band luminosity function parameters.
#[derive(Clone, Debug)]
pub struct TdeLuminosityFunction {
    /// Break luminosity log₁₀(L_g / erg s⁻¹).
    pub log_l_break: f64,
    /// Faint-end slope.
    pub gamma1: f64,
    /// Bright-end slope.
    pub gamma2: f64,
    /// Normalization in Mpc⁻³ yr⁻¹ dex⁻¹.
    pub n0: f64,
    /// Minimum observed log₁₀(L_g).
    pub log_l_min: f64,
    /// Maximum observed log₁₀(L_g).
    pub log_l_max: f64,
}

impl Default for TdeLuminosityFunction {
    /// Yao+2023 best-fit values.
    fn default() -> Self {
        Self {
            log_l_break: 43.13,
            gamma1: 0.26,
            gamma2: 2.58,
            n0: 2.87e-7,
            log_l_min: 42.68,
            log_l_max: 44.68,
        }
    }
}

impl TdeLuminosityFunction {
    /// Full Yao et al. (2023, ApJ 955, L6) luminosity function spanning `[41.3, 44.7]`
    /// (`total_rate ≈ 3.1e-7 Mpc^-3 yr^-1`, used in Karmen et al. 2026 Table 1 forecasts).
    pub fn yao2023_full() -> Self {
        Self {
            log_l_min: 41.30,
            log_l_max: 44.70,
            ..Self::default()
        }
    }

    /// Rate density φ(log L_g) in Mpc⁻³ yr⁻¹ dex⁻¹ at a given luminosity.
    pub fn phi(&self, log_lg: f64) -> f64 {
        let x = log_lg - self.log_l_break;
        self.n0 / (10f64.powf(self.gamma1 * x) + 10f64.powf(self.gamma2 * x))
    }

    /// Integrate LF over [log_l_min, log_l_max] → Mpc⁻³ yr⁻¹.
    pub fn integrate(&self, log_l_min: f64, log_l_max: f64, n_steps: usize) -> f64 {
        let n = n_steps.max(2);
        let d_log = (log_l_max - log_l_min) / n as f64;
        let mut sum = 0.0;
        for i in 0..=n {
            let ll = log_l_min + i as f64 * d_log;
            let w = if i == 0 || i == n { 0.5 } else { 1.0 };
            sum += w * self.phi(ll);
        }
        sum * d_log
    }

    /// Total integrated rate over the observed range.
    pub fn total_rate(&self) -> f64 {
        self.integrate(self.log_l_min, self.log_l_max, 1000)
    }
}

// ============================================================================
// BHMF Models
// ============================================================================

/// Black hole mass function evolution model.
#[derive(Clone, Debug)]
pub enum BhmfModel {
    /// Shankar, Weinberg & Miralda-Escudé (2009, ApJ 690, 20) semi-empirical evolution (`α = -1.46`).
    Shankar,
    /// Illustris/TNG cosmological hydro simulation evolution (`α = -0.82`).
    Illustris,
    /// Tabulated Shankar+2009 TDE-hosting (`10^5-10^8 Msun`) SMBH evolution curve (`Karmen et al. 2026`).
    ShankarTabulated,
    /// Tabulated IllustrisTNG (Habouzit et al. 2021, MNRAS 503, 1940) TDE-hosting SMBH evolution curve.
    IllustrisTabulated,
    /// Custom exponential with given α.
    Custom(f64),
}

impl BhmfModel {
    /// `N_BH(z) / N_BH(0)`: SMBH number density evolution normalized to unity at `z = 0`.
    pub fn evolution(&self, z: f64) -> f64 {
        let z_clamped = z.max(0.0);
        match self {
            BhmfModel::Shankar => (-1.46 * z_clamped).exp(),
            BhmfModel::Illustris => (-0.82 * z_clamped).exp(),
            BhmfModel::ShankarTabulated => {
                const Z_NODES: [f64; 9] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0];
                const VALS: [f64; 9] = [1.0, 0.47, 0.21, 0.090, 0.036, 0.0055, 0.00080, 0.00012, 0.00002];
                interp_log_table(&Z_NODES, &VALS, z_clamped)
            }
            BhmfModel::IllustrisTabulated => {
                const Z_NODES: [f64; 9] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0];
                const VALS: [f64; 9] = [1.0, 0.70, 0.42, 0.22, 0.11, 0.025, 0.0055, 0.0012, 0.00025];
                interp_log_table(&Z_NODES, &VALS, z_clamped)
            }
            BhmfModel::Custom(a) => (a * z_clamped).exp(),
        }
    }
}

fn interp_log_table(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        let slope = (ys[last].ln() - ys[last - 1].ln()) / (xs[last] - xs[last - 1]);
        return (ys[last].ln() + slope * (x - xs[last])).exp();
    }
    let idx = xs.partition_point(|&xi| xi < x).clamp(1, last);
    let t = (x - xs[idx - 1]) / (xs[idx] - xs[idx - 1]);
    (ys[idx - 1].ln() + t * (ys[idx].ln() - ys[idx - 1].ln())).exp()
}

// ============================================================================
// Galaxy-Scale Evolution Factors
// ============================================================================

/// Galaxy merger rate enhancement M(z).
///
/// f_pair(z) = 0.056 × (1+z)^5.910 × exp(-1.814×(1+z))
/// M(z) = [1 + (E-1)×f_pair(z)] / [1 + (E-1)×f_pair(0)]
pub fn merger_enhancement(z: f64, e_factor: f64) -> f64 {
    let f_pair = |z: f64| 0.056 * (1.0 + z).powf(5.910) * (-1.814 * (1.0 + z)).exp();
    (1.0 + (e_factor - 1.0) * f_pair(z)) / (1.0 + (e_factor - 1.0) * f_pair(0.0))
}

/// Nuclear stellar density evolution D(z) = (1+z)^(0.9α).
pub fn density_evolution(z: f64, alpha: f64) -> f64 {
    (1.0 + z).powf(0.9 * alpha)
}

/// Unobscured optical/UV TDE fraction `O(z)` relative to `z = 0`
/// (Karmen et al. 2026, ApJ 1006, 20; arXiv:2602.04947v2):
///
/// `f_obsc(z) = f₀ + (f_max - f₀) / (1 + exp(-k × ln(1+z)))`
/// `O(z) = (1 - f_obsc(z)) / (1 - f_obsc(0))`
///
/// Because `f_obsc(z)` is the dust-*obscured* fraction (increasing with cosmic dust density at
/// higher redshift), the optically observable fraction scales with `1 - f_obsc(z)` (`O(0) = 1`,
/// monotonically decreasing for `z > 0`).
pub fn dust_obscuration(z: f64) -> f64 {
    let f0 = 0.3;
    let f_max = 0.9;
    let k = 0.7;
    let f_obsc = |zp: f64| f0 + (f_max - f0) / (1.0 + (-k * (1.0 + zp.max(0.0)).ln()).exp());
    (1.0 - f_obsc(z)) / (1.0 - f_obsc(0.0))
}

/// IMF evolution I(z).
///
/// α(z) interpolates from 2.35 (Salpeter, z=0) to 2.081 (z=8).
/// I(z) = ⟨M²⟩_{α(z)} / ⟨M²⟩_{α₀}
pub fn imf_evolution(z: f64) -> f64 {
    let m_min = 0.1f64;
    let m_max = 100.0f64;
    let alpha_0 = 2.35;
    let alpha_z8 = 2.081;
    let alpha_z = alpha_0 + (alpha_z8 - alpha_0) * z.min(8.0) / 8.0;

    let mean_m2 = |alpha: f64| -> f64 {
        let num = if (alpha - 3.0).abs() < 1e-6 {
            (m_max / m_min).ln()
        } else {
            (m_max.powf(3.0 - alpha) - m_min.powf(3.0 - alpha)) / (3.0 - alpha)
        };
        let den = if (alpha - 1.0).abs() < 1e-6 {
            (m_max / m_min).ln()
        } else {
            (m_max.powf(1.0 - alpha) - m_min.powf(1.0 - alpha)) / (1.0 - alpha)
        };
        num / den
    };

    mean_m2(alpha_z) / mean_m2(alpha_0)
}

/// Combined galaxy-scale enhancement F(z) = M(z) × I(z) × D(z).
pub fn galaxy_effects(z: f64, e_factor: f64, density_alpha: f64) -> f64 {
    merger_enhancement(z, e_factor)
        * imf_evolution(z)
        * density_evolution(z, density_alpha)
}

// ============================================================================
// Lyman-alpha Cutoff
// ============================================================================

const LYMAN_ALPHA_NM: f64 = 121.567;

/// Maximum redshift before Lyman-alpha absorption blocks a filter.
pub fn z_lyman(lambda_obs_nm: f64) -> f64 {
    lambda_obs_nm / LYMAN_ALPHA_NM - 1.0
}

// ============================================================================
// TDE Lightcurve Visibility
// ============================================================================

/// Average visibility coefficients from ZTF Phase I optical TDE light-curve posteriors
/// (van Velzen et al. 2021, ApJ 908, 4; Hammerstein et al. 2023, ApJ 942, 9):
///
/// `log10(sigma / days) ~ N(0.85, 0.22^2)` (`<sigma> ≈ 8.0 d`)
/// `log10(tau   / days) ~ N(1.62, 0.22^2)` (`<tau>   ≈ 47.4 d`)
/// Rise: `t_rise = sigma * sqrt(2 * Δm / 1.086)`
/// Decay: `t_decay = tau * Δm / 1.086`
struct VisibilityCoeffs {
    /// `<sigma> * sqrt(2 / 1.086)`
    rise_coeff: f64,
    /// `<tau> / 1.086`
    decay_coeff: f64,
}

fn visibility_coeffs() -> VisibilityCoeffs {
    let n = 41;
    let mut w_sig = 0.0;
    let mut sigma_sum = 0.0;
    let mut w_tau = 0.0;
    let mut tau_sum = 0.0;
    for i in 0..n {
        let u = -3.0 + 6.0 * i as f64 / (n - 1) as f64;
        let w = (-0.5 * u * u).exp();
        let ls = (0.85 + 0.22 * u).clamp(0.3, 1.4);
        let lt = (1.62 + 0.22 * u).clamp(1.1, 2.3);
        sigma_sum += w * 10f64.powf(ls);
        w_sig += w;
        tau_sum += w * 10f64.powf(lt);
        w_tau += w;
    }
    let mean_sigma = sigma_sum / w_sig;
    let mean_tau = tau_sum / w_tau;
    VisibilityCoeffs {
        rise_coeff: mean_sigma * (2.0 / 1.0857362_f64).sqrt(),
        decay_coeff: mean_tau / 1.0857362,
    }
}

/// Minimum detectable log₁₀(L_g) at a given redshift and survey depth.
///
/// m_peak = -2.5×log₁₀(L_g) + 88.6 + μ + K < m_limit
/// → log₁₀(L_g) > (88.6 + μ + K - m_limit) / 2.5
fn log_lg_min(m_limit: f64, mu: f64, k_corr: f64) -> f64 {
    (88.6 + mu + k_corr - m_limit) / 2.5
}

// ============================================================================
// Survey Specification
// ============================================================================

/// Survey parameters for TDE rate computation.
#[derive(Clone, Debug)]
pub struct TdeRateSurvey {
    /// Human-readable survey or filter tier identifier (e.g. `"Rubin (LSST)"`).
    pub name: String,
    /// Effective survey sky area in square degrees.
    pub area_deg2: f64,
    /// Primary bandpass filter configuration used for K-corrections and magnitude limits.
    pub best_filter: BandConfig,
    /// Effective peak detection threshold in AB magnitudes (e.g. single-visit 5σ depth minus classification margin).
    pub m_limit: f64,
    /// Whether the survey takes time-domain light curves (if true, survey duration is scaled by `1 / (1 + z)` dilation).
    pub is_time_domain: bool,
    /// Fraction of the year the survey actively observes (e.g., 0.5 for DDFs).
    pub seasonal_coverage: f64,
}

// ============================================================================
// Rate Result
// ============================================================================

/// Result of a TDE rate forecast.
#[derive(Clone, Debug)]
pub struct TdeRateResult {
    /// Median annual detection count.
    pub n_median: f64,
    /// 16th percentile.
    pub n_16: f64,
    /// 84th percentile.
    pub n_84: f64,
    /// Median redshift of detected TDEs.
    pub z_median: f64,
    /// Mean redshift of detected TDEs.
    pub z_mean: f64,
    /// Maximum redshift with significant rate.
    pub z_max: f64,
}

// ============================================================================
// Main Rate Integral
// ============================================================================

/// Compute annual TDE detection rate for a survey configuration.
///
/// Implements Karmen et al. (2026, ApJ 1006, 20; arXiv:2602.04947v2) Eq. 1 with cross-band
/// Hogg et al. (2002, Eq. 13) K-corrections `K_{gR}(z)` from the Yao et al. (2023) rest-frame
/// g-band luminosity function into `survey.best_filter` and Monte Carlo sampling over:
/// - `E`: merger enhancement factor, `U(10, 100)`
/// - `density_alpha`: nuclear density evolution slope, `U(1, 2)`
///
/// Pass `temperature_k <= 0.0` to marginalize over the empirical Yao et al. (2023, ApJ 955, L6)
/// optical TDE blackbody temperature distribution (`log10(T_bb / K) ~ N(4.35, 0.15^2)`).
pub fn compute_tde_rate(
    survey: &TdeRateSurvey,
    lf: &TdeLuminosityFunction,
    bhmf: &BhmfModel,
    cosmo: &Cosmology,
    temperature_k: f64,
    n_mc: usize,
    seed: u64,
) -> TdeRateResult {
    compute_tde_rate_multiband(survey, &[], lf, bhmf, cosmo, temperature_k, n_mc, seed)
}

/// Like [`compute_tde_rate`], additionally accepting extra `(BandConfig, m_limit)` filter pairs
/// (such as the ROTAC 2025 Roman HLTDS `F062/F087/F106/F129/F158/F184` filter set) so that at each
/// redshift `z` and blackbody temperature `T_bb` a TDE is detected if it clears `m_limit` in *any*
/// active filter below its Lyman-alpha cutoff.
#[allow(clippy::too_many_arguments)]
pub fn compute_tde_rate_multiband(
    survey: &TdeRateSurvey,
    extra_filters: &[(BandConfig, f64)],
    lf: &TdeLuminosityFunction,
    bhmf: &BhmfModel,
    cosmo: &Cosmology,
    temperature_k: f64,
    n_mc: usize,
    seed: u64,
) -> TdeRateResult {
    let f_sky = survey.area_deg2 / 41252.96125;

    let mut all_filters: Vec<(BandConfig, f64)> = Vec::with_capacity(1 + extra_filters.len());
    all_filters.push((survey.best_filter.clone(), survey.m_limit));
    all_filters.extend_from_slice(extra_filters);

    let z_ly = all_filters
        .iter()
        .map(|(b, _)| z_lyman(b.central_wavelength_nm))
        .fold(0.02_f64, f64::max);
    let z_max_grid = z_ly.min(6.0);

    // Redshift grid
    let n_z = 200;
    let z_edges: Vec<f64> = (0..=n_z)
        .map(|i| 0.01 + (z_max_grid - 0.01) * i as f64 / n_z as f64)
        .collect();
    let z_centers: Vec<f64> = (0..n_z)
        .map(|i| 0.5 * (z_edges[i] + z_edges[i + 1]))
        .collect();
    let dz: Vec<f64> = (0..n_z).map(|i| z_edges[i + 1] - z_edges[i]).collect();

    // Pre-compute cosmology
    let dv_dz_sky: Vec<f64> = z_centers
        .iter()
        .map(|&z| cosmo.dv_dz(z) * 1e9 * 4.0 * std::f64::consts::PI * f_sky)
        .collect();
    let d_l_pc: Vec<f64> = z_centers
        .iter()
        .map(|&z| cosmo.luminosity_distance(z) * 1e6)
        .collect();

    // Pre-compute BHMF and unobscured fraction O(z)
    let nbh: Vec<f64> = z_centers.iter().map(|&z| bhmf.evolution(z)).collect();
    let oz: Vec<f64> = z_centers.iter().map(|&z| dust_obscuration(z)).collect();

    // Temperature quadrature nodes: single temperature if temperature_k > 0, else 9-node
    // Gauss-weighted Yao et al. (2023, ApJ 955, L6) log-normal distribution.
    let temp_weights: Vec<(f64, f64)> = if temperature_k > 0.0 {
        vec![(temperature_k, 1.0)]
    } else {
        let mut tw = Vec::with_capacity(9);
        let mut w_sum = 0.0;
        for k in 0..9 {
            let log_t = 4.10 + (4.65 - 4.10) * k as f64 / 8.0;
            let w = (-0.5 * ((log_t - 4.35) / 0.15).powi(2)).exp();
            w_sum += w;
            tw.push((10f64.powf(log_t), w));
        }
        for entry in &mut tw {
            entry.1 /= w_sum;
        }
        tw
    };

    // Rest-frame g-band bandpass (400-552 nm) matching Yao et al. (2023) L_g definition
    let g_rest_filter = TopHatFilter::from_nm(400.0, 552.0);
    let obs_filters: Vec<(TopHatFilter, f64, f64)> = all_filters
        .iter()
        .map(|(b, m_lim)| {
            (
                TopHatFilter::from_band_config(b),
                *m_lim,
                z_lyman(b.central_wavelength_nm),
            )
        })
        .collect();

    // Luminosity grid
    let n_lg = 200;
    let d_log_lg = (lf.log_l_max - lf.log_l_min) / n_lg as f64;
    let log_lgs: Vec<f64> = (0..=n_lg)
        .map(|i| lf.log_l_min + i as f64 * d_log_lg)
        .collect();
    let phi: Vec<f64> = log_lgs.iter().map(|&ll| lf.phi(ll)).collect();

    let vc = visibility_coeffs();

    // Pre-compute temperature-marginalized rate integrand per z bin
    let mut rate_integrand = vec![0.0_f64; n_z];
    for &(t_bb, w_t) in &temp_weights {
        let sed = BlackbodySed {
            temperature_k: t_bb,
        };
        for i in 0..n_z {
            let z = z_centers[i];
            let mu = 5.0 * (d_l_pc[i] / 10.0).log10();

            // Select the most sensitive active filter (minimum detectable log10 L_g, equivalently
            // largest m_limit - K_{gR}(z)) below its Lyman-alpha absorption cutoff.
            let mut best_eff_margin = f64::NEG_INFINITY;
            for (obs_f, m_lim, z_ly_f) in &obs_filters {
                if z < *z_ly_f {
                    let kc = k_correction_cross_band(&sed, &g_rest_filter, obs_f, z, 120);
                    let eff_margin = *m_lim - kc;
                    if eff_margin > best_eff_margin {
                        best_eff_margin = eff_margin;
                    }
                }
            }
            if !best_eff_margin.is_finite() {
                continue;
            }

            let llg_min = log_lg_min(best_eff_margin, mu, 0.0).max(lf.log_l_min);
            let mut sum = 0.0;
            for j in 0..=n_lg {
                if log_lgs[j] < llg_min {
                    continue;
                }
                let eps = if survey.is_time_domain {
                    1.0
                } else {
                    let delta_mag = best_eff_margin - (-2.5 * log_lgs[j] + 88.6 + mu);
                    if delta_mag <= 0.0 {
                        0.0
                    } else {
                        let t_vis = vc.rise_coeff * delta_mag.sqrt() + vc.decay_coeff * delta_mag;
                        (t_vis * (1.0 + z) / 365.25).min(1.0)
                    }
                };
                let w = if j == 0 || j == n_lg { 0.5 } else { 1.0 };
                sum += w * phi[j] * eps;
            }
            rate_integrand[i] += w_t * sum * d_log_lg;
        }
    }

    // Monte Carlo over uncertain parameters
    let mut rng = StdRng::seed_from_u64(seed);
    let e_dist = Uniform::new(10.0, 100.0).unwrap();
    let alpha_dist = Uniform::new(1.0, 2.0).unwrap();

    let mut n_samples = Vec::with_capacity(n_mc);
    let mut z_med_samples = Vec::with_capacity(n_mc);
    let mut z_mean_samples = Vec::with_capacity(n_mc);
    let mut z_max_samples = Vec::with_capacity(n_mc);

    for _ in 0..n_mc {
        let e = e_dist.sample(&mut rng);
        let density_alpha = alpha_dist.sample(&mut rng);

        // Galaxy effects vary per MC draw
        let fz: Vec<f64> = z_centers
            .iter()
            .map(|&z| galaxy_effects(z, e, density_alpha))
            .collect();

        // dN/dz = rate_integrand × F(z) × N_BH(z) × O(z) × dV/dz_sky / (1+z)
        let dn_dz: Vec<f64> = (0..n_z)
            .map(|i| {
                rate_integrand[i] * fz[i] * nbh[i] * oz[i] * dv_dz_sky[i]
                    / (1.0 + z_centers[i])
                    * survey.seasonal_coverage
            })
            .collect();

        let n_total: f64 = dn_dz.iter().zip(dz.iter()).map(|(dn, dz)| dn * dz).sum();
        n_samples.push(n_total);

        if n_total > 0.0 {
            let mut cum = 0.0;
            let mut z_med = 0.0;
            let mut z_mean_val = 0.0;
            for i in 0..n_z {
                let contrib = dn_dz[i] * dz[i];
                cum += contrib;
                z_mean_val += z_centers[i] * contrib;
                if z_med == 0.0 && cum >= 0.5 * n_total {
                    // Linear interpolation
                    z_med = z_centers[i];
                }
            }
            z_mean_val /= n_total;

            let peak = dn_dz.iter().cloned().fold(0.0f64, f64::max);
            let z_max_val = z_centers
                .iter()
                .zip(dn_dz.iter())
                .rev()
                .find(|(_, &dn)| dn > 0.001 * peak)
                .map(|(&z, _)| z)
                .unwrap_or(0.0);

            z_med_samples.push(z_med);
            z_mean_samples.push(z_mean_val);
            z_max_samples.push(z_max_val);
        } else {
            z_med_samples.push(0.0);
            z_mean_samples.push(0.0);
            z_max_samples.push(0.0);
        }
    }

    n_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    z_med_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    z_mean_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    z_max_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let median = |v: &[f64]| {
        let n = v.len();
        if n % 2 == 0 {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        } else {
            v[n / 2]
        }
    };
    let percentile = |v: &[f64], p: f64| {
        let idx = (p / 100.0 * (v.len() - 1) as f64).round() as usize;
        v[idx.min(v.len() - 1)]
    };

    TdeRateResult {
        n_median: median(&n_samples),
        n_16: percentile(&n_samples, 16.0),
        n_84: percentile(&n_samples, 84.0),
        z_median: median(&z_med_samples),
        z_mean: median(&z_mean_samples),
        z_max: median(&z_max_samples),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_luminosity_function_break() {
        let lf = TdeLuminosityFunction::default();
        // At the break: phi = N0 / (1 + 1) = N0/2
        let phi_break = lf.phi(lf.log_l_break);
        assert!(
            (phi_break - lf.n0 / 2.0).abs() < 1e-15,
            "phi at break = {}, expected {}",
            phi_break,
            lf.n0 / 2.0
        );
    }

    #[test]
    fn test_luminosity_function_total() {
        let lf = TdeLuminosityFunction::default();
        let rate = lf.total_rate();
        // Should be ~1.45e-7 Mpc^-3 yr^-1 over observed range
        assert!(
            (rate - 1.45e-7).abs() < 0.1e-7,
            "Total LF rate = {:.2e}, expected ~1.45e-7",
            rate
        );
    }

    #[test]
    fn test_bhmf_z0() {
        assert!((BhmfModel::Shankar.evolution(0.0) - 1.0).abs() < 1e-10);
        assert!((BhmfModel::Illustris.evolution(0.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_bhmf_shankar_declines() {
        // Shankar declines faster than Illustris
        assert!(BhmfModel::Shankar.evolution(1.0) < BhmfModel::Illustris.evolution(1.0));
    }

    #[test]
    fn test_galaxy_effects_z0() {
        let f = galaxy_effects(0.0, 30.0, 1.5);
        assert!((f - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_galaxy_effects_increases() {
        // Galaxy effects should increase with z
        assert!(galaxy_effects(1.0, 30.0, 1.5) > galaxy_effects(0.0, 30.0, 1.5));
    }

    #[test]
    fn test_z_lyman() {
        // g-band (482nm): z_Ly ≈ 2.96
        assert!((z_lyman(482.0) - 2.96).abs() < 0.1);
        // F062 (620nm): z_Ly ≈ 4.10
        assert!((z_lyman(620.0) - 4.10).abs() < 0.1);
    }

    #[test]
    fn test_dust_obscuration_z0() {
        assert!((dust_obscuration(0.0) - 1.0).abs() < 1e-10);
        // Unobscured optical fraction O(z) = (1 - f_obsc(z)) / (1 - f_obsc(0)) must decrease with z.
        assert!(dust_obscuration(1.0) < 1.0 && dust_obscuration(2.0) < dust_obscuration(1.0));
    }

    #[test]
    fn test_imf_evolution_z0() {
        assert!((imf_evolution(0.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_tde_rate_rubin_illustris() {
        let cosmo = Cosmology::default();
        let lf = TdeLuminosityFunction::yao2023_full();
        let survey = TdeRateSurvey {
            name: "Rubin (LSST)".to_string(),
            area_deg2: 18000.0,
            best_filter: BandConfig {
                central_wavelength_nm: 482.0,
                width_nm: 140.0,
                typical_seeing_arcsec: 0.87,
                single_visit_depth: 25.0,
                sky_brightness: 22.24,
            },
            // Karmen et al. (2026, Section 3) 1-mag peak-above-single-visit completeness cut (25.0 - 1.0 = 24.0)
            m_limit: 24.0,
            is_time_domain: true,
            seasonal_coverage: 1.0,
        };
        let result = compute_tde_rate(&survey, &lf, &BhmfModel::Illustris, &cosmo, 0.0, 100, 42);

        // Karmen et al. (2026) Table 1: 26,873/yr for Rubin WFD Illustris.
        assert!(
            result.n_median > 20000.0 && result.n_median < 35000.0,
            "Rubin Illustris N = {:.0}, expected ~26,873",
            result.n_median
        );
    }

    #[test]
    fn test_compute_tde_rate_roman_deep() {
        let cosmo = Cosmology::default();
        let lf = TdeLuminosityFunction::default();
        let survey = TdeRateSurvey {
            name: "Roman HLTDS (deep)".to_string(),
            area_deg2: 6.0,
            best_filter: BandConfig {
                central_wavelength_nm: 620.0,
                width_nm: 180.0,
                typical_seeing_arcsec: 0.11,
                single_visit_depth: 26.95,
                sky_brightness: 23.0,
            },
            m_limit: 26.95,
            is_time_domain: true,
            seasonal_coverage: 1.0,
        };
        let result = compute_tde_rate(&survey, &lf, &BhmfModel::Shankar, &cosmo, 30000.0, 100, 42);

        // Paper: 14.2. Our Python gives ~14.6. Should be close.
        assert!(
            result.n_median > 5.0 && result.n_median < 50.0,
            "Roman deep Shankar N = {:.1}, expected ~14",
            result.n_median
        );
    }
}
