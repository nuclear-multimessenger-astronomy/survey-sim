use crate::types::Cosmology;

/// Result of recovering a volumetric rate from observed detections.
#[derive(Clone, Debug)]
pub struct RateRecovery {
    /// Injected volumetric rate in Gpc^-3 yr^-1.
    pub input_rate: f64,
    /// Recovered volumetric rate in Gpc^-3 yr^-1.
    pub recovered_rate: f64,
    /// Expected number of real detections over the survey.
    pub n_expected_detections: f64,
    /// Effective volume-time: Omega * T * integral(eff(z) dV/dz dz) in Gpc^3 yr.
    pub effective_vt: f64,
    /// 1-sigma lower bound on recovered rate.
    pub poisson_lower_1sig: f64,
    /// 1-sigma upper bound on recovered rate.
    pub poisson_upper_1sig: f64,
    /// 2-sigma lower bound on recovered rate.
    pub poisson_lower_2sig: f64,
    /// 2-sigma upper bound on recovered rate.
    pub poisson_upper_2sig: f64,
    /// Whether input rate is within 1-sigma interval.
    pub consistent_1sig: bool,
    /// Whether input rate is within 2-sigma interval.
    pub consistent_2sig: bool,
}

impl std::fmt::Display for RateRecovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let lower = self.recovered_rate - self.poisson_lower_2sig;
        let upper = self.poisson_upper_2sig - self.recovered_rate;
        writeln!(
            f,
            "  Recovered: {:.2} +{:.2}/-{:.2} Gpc^-3 yr^-1 (input: {:.2}, 2sig consistent: {})",
            self.recovered_rate,
            upper,
            lower,
            self.input_rate,
            if self.consistent_2sig { "yes" } else { "no" },
        )
    }
}

/// Recover the volumetric rate from observed detections by inverting the rate integral.
///
/// `R_recovered = N_det / (T * Omega * integral[eff(z) * dV/dz dz])`
///
/// Poisson confidence intervals use Gaussian approximation (sigma = R / sqrt(N)).
/// For low N, uses Gehrels (1986) upper limits.
pub fn recover_rate(
    efficiency_vs_z: &[(f64, f64)],
    n_expected_detections: f64,
    survey_duration_years: f64,
    survey_omega_sr: f64,
    input_rate: f64,
    cosmo: &Cosmology,
) -> RateRecovery {
    // Compute effective VT by calling compute_rate with unit volumetric rate.
    // compute_rate(eff, 1.0, Omega, cosmo) gives detections/yr per unit rate.
    // Multiply by T to get VT in Gpc^3 yr.
    let rate_per_unit = compute_rate(efficiency_vs_z, 1.0, survey_omega_sr, cosmo);
    let effective_vt = rate_per_unit * survey_duration_years;
    recover_rate_from_vt(effective_vt, n_expected_detections, input_rate)
}

/// Recover the volumetric rate and Poisson confidence intervals directly from an exact
/// effective volume-time `<VT>` (Gpc^3 yr) and expected detection count.
pub fn recover_rate_from_vt(
    effective_vt: f64,
    n_expected_detections: f64,
    input_rate: f64,
) -> RateRecovery {

    let recovered_rate = if effective_vt > 0.0 {
        n_expected_detections / effective_vt
    } else {
        0.0
    };

    // Poisson uncertainty: sigma_N = sqrt(N), so sigma_R = R / sqrt(N).
    // For low N, use Gehrels (1986): upper = N + 1 + sqrt(N + 0.75).
    let (lower_1sig, upper_1sig, lower_2sig, upper_2sig) = if n_expected_detections > 0.0 {
        let n = n_expected_detections;
        if n >= 20.0 {
            // Gaussian approximation.
            let sigma_r = recovered_rate / n.sqrt();
            (
                (recovered_rate - sigma_r).max(0.0),
                recovered_rate + sigma_r,
                (recovered_rate - 2.0 * sigma_r).max(0.0),
                recovered_rate + 2.0 * sigma_r,
            )
        } else {
            // Gehrels (1986) for low-N Poisson intervals.
            let n_upper_1sig = n + 1.0 + (n + 0.75).sqrt();
            let n_lower_1sig = if n > 0.0 {
                n * (1.0 - 1.0 / (9.0 * n) - 1.0 / (3.0 * n.sqrt())).powi(3).max(0.0)
            } else {
                0.0
            };
            let n_upper_2sig = n + 2.0 + 2.0 * (n + 1.0).sqrt();
            let n_lower_2sig = if n > 1.0 {
                n * (1.0 - 1.0 / (9.0 * n) - 2.0 / (3.0 * n.sqrt())).powi(3).max(0.0)
            } else {
                0.0
            };
            (
                n_lower_1sig / effective_vt,
                n_upper_1sig / effective_vt,
                n_lower_2sig / effective_vt,
                n_upper_2sig / effective_vt,
            )
        }
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    let consistent_1sig = input_rate >= lower_1sig && input_rate <= upper_1sig;
    let consistent_2sig = input_rate >= lower_2sig && input_rate <= upper_2sig;

    RateRecovery {
        input_rate,
        recovered_rate,
        n_expected_detections,
        effective_vt,
        poisson_lower_1sig: lower_1sig,
        poisson_upper_1sig: upper_1sig,
        poisson_lower_2sig: lower_2sig,
        poisson_upper_2sig: upper_2sig,
        consistent_1sig,
        consistent_2sig,
    }
}

/// Result of computing a rate upper limit from zero (or few) detections.
#[derive(Clone, Debug)]
pub struct RateUpperLimit {
    /// Observed number of detections.
    pub n_observed: u64,
    /// Confidence level (e.g., 0.90 for 90% CL).
    pub confidence_level: f64,
    /// Poisson upper limit on count (e.g., 2.303 for 90% CL with 0 obs).
    pub n_upper: f64,
    /// Effective volume-time in Gpc^3 yr.
    pub effective_vt: f64,
    /// Upper limit on volumetric rate in Gpc^-3 yr^-1.
    pub rate_upper: f64,
    /// Survey duration in years.
    pub survey_duration_years: f64,
    /// Survey solid angle in steradians.
    pub survey_omega_sr: f64,
}

impl std::fmt::Display for RateUpperLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "Rate Upper Limit ({:.0}% CL):",
            self.confidence_level * 100.0
        )?;
        writeln!(f, "  N_observed: {}", self.n_observed)?;
        writeln!(f, "  N_upper (Poisson): {:.3}", self.n_upper)?;
        writeln!(f, "  Effective VT: {:.6} Gpc^3 yr", self.effective_vt)?;
        writeln!(
            f,
            "  R_upper: {:.1} Gpc^-3 yr^-1",
            self.rate_upper
        )
    }
}

/// Compute the one-sided Poisson upper limit on the mean count, given `n_observed`
/// events at the requested confidence level.
///
/// This is the exact (Garwood) classical upper limit: the mean `mu_up` such that
/// `P(X <= n_observed | mu_up) = 1 - CL` for `X ~ Poisson(mu_up)`. The Poisson CDF
/// is strictly decreasing in `mu`, so we bracket and bisect — no special-function
/// dependency needed, and the result varies smoothly with the confidence level
/// (unlike the old bucketed Gehrels approximation, which returned identical limits
/// for 90% and 95%).
///
/// For `n_observed = 0` this reduces to the familiar exact result `mu_up = -ln(1 - CL)`
/// (e.g. 2.303 at 90%, 2.996 at 95%, 4.605 at 99%).
pub fn poisson_upper_limit(n_observed: u64, confidence_level: f64) -> f64 {
    let cl = confidence_level.clamp(0.0, 1.0 - 1e-12);
    let target = 1.0 - cl; // want CDF(n | mu) = target
    let n = n_observed;

    // Poisson CDF: P(X <= n | mu) = sum_{k=0}^{n} e^{-mu} mu^k / k!.
    let cdf = |mu: f64| -> f64 {
        if mu <= 0.0 {
            return 1.0;
        }
        let mut term = (-mu).exp(); // k = 0
        let mut sum = term;
        for k in 1..=n {
            term *= mu / k as f64;
            sum += term;
        }
        sum.min(1.0)
    };

    // CDF is monotonically decreasing in mu; grow the upper bracket until it
    // falls below the target, then bisect.
    let mut lo = 0.0_f64;
    let mut hi = (n as f64 + 1.0).max(1.0);
    let mut guard = 0;
    while cdf(hi) > target && guard < 200 {
        hi *= 2.0;
        guard += 1;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if cdf(mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Compute a rate upper limit from an efficiency curve, observed count, and survey parameters.
///
/// R_upper = N_upper / (T × Omega × ∫ eff(z) × dV/dz dz)
pub fn compute_rate_upper_limit(
    efficiency_vs_z: &[(f64, f64)],
    n_observed: u64,
    survey_duration_years: f64,
    survey_omega_sr: f64,
    confidence_level: f64,
    cosmo: &Cosmology,
) -> RateUpperLimit {
    let rate_per_unit = compute_rate(efficiency_vs_z, 1.0, survey_omega_sr, cosmo);
    let effective_vt = rate_per_unit * survey_duration_years;

    let n_upper = poisson_upper_limit(n_observed, confidence_level);

    let rate_upper = if effective_vt > 0.0 {
        n_upper / effective_vt
    } else {
        f64::INFINITY
    };

    RateUpperLimit {
        n_observed,
        confidence_level,
        n_upper,
        effective_vt,
        rate_upper,
        survey_duration_years,
        survey_omega_sr,
    }
}

/// Summary of expected detection rates.
#[derive(Clone, Debug)]
pub struct RateSummary {
    /// Transient type name.
    pub transient_type: String,
    /// Assumed volumetric rate in Gpc^-3 yr^-1.
    pub volumetric_rate: f64,
    /// Expected detections per year.
    pub detections_per_year: f64,
    /// Expected detections over the full survey duration.
    pub detections_total: f64,
    /// Overall detection efficiency (fraction of simulated transients detected).
    pub overall_efficiency: f64,
    /// Survey solid angle in steradians.
    pub survey_omega_sr: f64,
    /// Maximum redshift considered.
    pub z_max: f64,
    /// Rate recovery result (if computed).
    pub recovery: Option<RateRecovery>,
}

impl std::fmt::Display for RateSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Rate Summary: {}", self.transient_type)?;
        writeln!(f, "  Volumetric rate: {:.1} Gpc^-3 yr^-1", self.volumetric_rate)?;
        writeln!(f, "  z_max: {:.2}", self.z_max)?;
        writeln!(f, "  Overall efficiency: {:.4}", self.overall_efficiency)?;
        writeln!(f, "  Detections/yr: {:.1}", self.detections_per_year)?;
        writeln!(f, "  Total detections: {:.1}", self.detections_total)?;
        if let Some(ref recovery) = self.recovery {
            write!(f, "{}", recovery)?;
        }
        Ok(())
    }
}

/// Cosmic star-formation rate density evolution `R(z) / R(0)` normalized to unity at `z = 0`
/// (Madau & Dickinson 2014, ARA&A 52, 415, Eq. 15; Hopkins & Beacom 2006, ApJ 651, 142):
///
/// `ψ(z) / ψ(0) = (1 + z)^2.7 * [1 + (1 / 2.9)^5.6] / [1 + ((1 + z) / 2.9)^5.6]`
pub fn madau_dickinson_sfr_evolution(z: f64) -> f64 {
    let z1 = 1.0 + z.max(0.0);
    let norm0 = 1.0 + (1.0_f64 / 2.9).powf(5.6);
    z1.powf(2.7) * norm0 / (1.0 + (z1 / 2.9).powf(5.6))
}

/// Compute expected detection rate by integrating efficiency and comoving rate evolution `R(z)/R(0)` over redshift.
///
/// `rate/yr = R_vol(0) × Ω × ∫ eff(z) × [R(z)/R(0)] × dV/dz / (1+z) dz`
pub fn compute_rate_with_evolution<F>(
    efficiency_vs_z: &[(f64, f64)],
    volumetric_rate: f64,
    survey_omega_sr: f64,
    cosmo: &Cosmology,
    rate_evolution: F,
) -> f64
where
    F: Fn(f64) -> f64,
{
    if efficiency_vs_z.len() < 2 {
        return 0.0;
    }

    let mut integral = 0.0;
    for i in 0..efficiency_vs_z.len() - 1 {
        let (z0, eff0) = efficiency_vs_z[i];
        let (z1, eff1) = efficiency_vs_z[i + 1];
        let dz = z1 - z0;

        let dvdz0 = cosmo.dv_dz(z0);
        let dvdz1 = cosmo.dv_dz(z1);

        let f0 = eff0 * rate_evolution(z0) * dvdz0 / (1.0 + z0);
        let f1 = eff1 * rate_evolution(z1) * dvdz1 / (1.0 + z1);
        integral += 0.5 * (f0 + f1) * dz;
    }

    volumetric_rate * integral * survey_omega_sr
}

/// Compute expected detection rate by integrating efficiency over redshift (constant comoving rate `R(z) = R(0)`).
pub fn compute_rate(
    efficiency_vs_z: &[(f64, f64)],
    volumetric_rate: f64,
    survey_omega_sr: f64,
    cosmo: &Cosmology,
) -> f64 {
    compute_rate_with_evolution(efficiency_vs_z, volumetric_rate, survey_omega_sr, cosmo, |_| 1.0)
}

/// Estimate the survey solid angle from the number of unique HEALPix pixels
/// with observations.
///
/// Omega = n_pixels * pixel_area, where pixel_area = 4pi / (12 * nside^2).
pub fn estimate_survey_omega(n_pixels: usize, nside: u32) -> f64 {
    let pixel_area = 4.0 * std::f64::consts::PI / (12.0 * (nside as f64).powi(2));
    n_pixels as f64 * pixel_area
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_rate_zero_efficiency() {
        let eff = vec![(0.0, 0.0), (0.1, 0.0), (0.2, 0.0)];
        let cosmo = Cosmology::default();
        let rate = compute_rate(&eff, 1000.0, 1.0, &cosmo);
        assert!((rate).abs() < 1e-10);
    }

    #[test]
    fn test_compute_rate_full_efficiency() {
        let cosmo = Cosmology::default();
        // With 100% efficiency, rate should be R_vol * V(z_max) * (Omega/4pi).
        let eff: Vec<(f64, f64)> = (0..=20)
            .map(|i| {
                let z = i as f64 * 0.01;
                (z, 1.0)
            })
            .collect();
        let rate = compute_rate(&eff, 1000.0, 4.0 * std::f64::consts::PI, &cosmo);
        // Should be ~ R_vol * V(0.2) ~ 1000 * ~1 Gpc^3 = ~1000 /yr.
        assert!(rate > 100.0);
    }

    #[test]
    fn test_recover_rate_roundtrip() {
        let cosmo = Cosmology::default();
        // Perfect efficiency out to z=0.2.
        let eff: Vec<(f64, f64)> = (0..=20)
            .map(|i| {
                let z = i as f64 * 0.01;
                (z, 1.0)
            })
            .collect();
        let omega = 4.0 * std::f64::consts::PI; // full sky
        let input_rate = 100.0; // Gpc^-3 yr^-1
        let t_survey = 10.0; // years
        let rate_per_yr = compute_rate(&eff, input_rate, omega, &cosmo);
        let n_det = rate_per_yr * t_survey;
        let recovery = recover_rate(&eff, n_det, t_survey, omega, input_rate, &cosmo);
        // Should recover exactly (no MC noise with analytic efficiency).
        assert!(
            (recovery.recovered_rate - input_rate).abs() < 1e-6,
            "Expected {}, got {}",
            input_rate,
            recovery.recovered_rate
        );
        assert!(recovery.consistent_1sig);
        assert!(recovery.consistent_2sig);
    }

    #[test]
    fn test_estimate_survey_omega() {
        let nside = 64;
        let total_pixels = 12 * nside as usize * nside as usize;
        let omega = estimate_survey_omega(total_pixels, nside);
        // Full sky should be 4pi.
        assert!((omega - 4.0 * std::f64::consts::PI).abs() < 0.01);
    }

    #[test]
    fn test_poisson_upper_limit_zero_observed() {
        // Exact closed form for n=0: mu_up = -ln(1 - CL).
        for &cl in &[0.68_f64, 0.90, 0.95, 0.99] {
            let want = -(1.0 - cl).ln();
            let got = poisson_upper_limit(0, cl);
            assert!(
                (got - want).abs() < 1e-6,
                "n=0 CL={cl}: want {want}, got {got}"
            );
        }
    }

    #[test]
    fn test_poisson_upper_limit_monotonic_in_cl() {
        // Regression for the old bucketed Gehrels approximation, which returned
        // identical limits for 90% and 95%. The limit must strictly increase
        // with CL at every observed count.
        for n in [0u64, 1, 5, 20] {
            let l90 = poisson_upper_limit(n, 0.90);
            let l95 = poisson_upper_limit(n, 0.95);
            let l99 = poisson_upper_limit(n, 0.99);
            assert!(l90 < l95, "n={n}: 90% ({l90}) should be < 95% ({l95})");
            assert!(l95 < l99, "n={n}: 95% ({l95}) should be < 99% ({l99})");
        }
    }

    #[test]
    fn test_poisson_upper_limit_garwood_values() {
        // Garwood one-sided 90% upper limits vs the chi-square reference
        // mu_up = 0.5 * chi2inv(0.90, 2(n+1)): n=1 -> 3.8897, n=5 -> 9.2747.
        assert!((poisson_upper_limit(1, 0.90) - 3.8897).abs() < 1e-3);
        assert!((poisson_upper_limit(5, 0.90) - 9.2747).abs() < 1e-3);
    }
}
