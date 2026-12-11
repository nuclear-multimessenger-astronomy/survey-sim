//! Broadband K-corrections for spectral energy distributions through filter bandpasses.
//!
//! Provides general-purpose K-correction computation for arbitrary SEDs (blackbody,
//! power-law, tabulated) observed through instrument filter bandpasses. This replaces
//! the bolometric approximation in [`super::cosmology::k_correction_bolometric`] with
//! physically motivated SED-through-bandpass integration.

use crate::instrument::BandConfig;

/// Physical constants (CODATA 2018 SI).
const H_PLANCK: f64 = 6.62607015e-34; // J·s
const K_BOLTZMANN: f64 = 1.380649e-23; // J/K
const C_LIGHT: f64 = 2.99792458e8; // m/s

/// Spectral energy distribution trait.
///
/// Only the relative shape matters for K-corrections — absolute normalization cancels.
pub trait Sed {
    /// Spectral radiance (or flux density `F_nu`) at frequency `nu_hz` in arbitrary units.
    fn spectral_radiance(&self, nu_hz: f64) -> f64;
}

/// Planck blackbody at a fixed temperature.
#[derive(Clone, Debug)]
pub struct BlackbodySed {
    /// Blackbody photospheric temperature in Kelvin.
    pub temperature_k: f64,
}

impl Sed for BlackbodySed {
    fn spectral_radiance(&self, nu_hz: f64) -> f64 {
        if self.temperature_k <= 0.0 || nu_hz <= 0.0 {
            return 0.0;
        }
        let x = (H_PLANCK * nu_hz / (K_BOLTZMANN * self.temperature_k)).min(500.0);
        if x <= 0.0 {
            return 0.0;
        }
        2.0 * H_PLANCK * nu_hz.powi(3) / (C_LIGHT * C_LIGHT) / x.exp_m1()
    }
}

/// Power-law SED: F_nu proportional to nu^alpha.
#[derive(Clone, Debug)]
pub struct PowerLawSed {
    /// Spectral index `α` in `F_ν ∝ ν^α`.
    pub spectral_index: f64,
}

impl Sed for PowerLawSed {
    fn spectral_radiance(&self, nu_hz: f64) -> f64 {
        nu_hz.powf(self.spectral_index)
    }
}

/// Top-hat filter bandpass defined by wavelength range.
#[derive(Clone, Debug)]
pub struct TopHatFilter {
    /// Minimum wavelength in meters.
    pub lambda_min_m: f64,
    /// Maximum wavelength in meters.
    pub lambda_max_m: f64,
}

impl TopHatFilter {
    /// Construct from a [`BandConfig`], using central_wavelength ± width/2.
    pub fn from_band_config(band: &BandConfig) -> Self {
        let center = band.central_wavelength_nm * 1e-9;
        let half_width = band.width_nm * 1e-9 / 2.0;
        Self {
            lambda_min_m: center - half_width,
            lambda_max_m: center + half_width,
        }
    }

    /// Construct from wavelength bounds in nanometers.
    pub fn from_nm(lambda_min_nm: f64, lambda_max_nm: f64) -> Self {
        Self {
            lambda_min_m: lambda_min_nm * 1e-9,
            lambda_max_m: lambda_max_nm * 1e-9,
        }
    }
}

/// Cross-band AB photon-counting K-correction `K_{QR}(z)` from rest-frame filter `Q`
/// (`rest_filter`) to observer-frame filter `R` (`obs_filter`), implementing
/// Hogg, Baldry, Blanton & Eisenstein (2002, arXiv:astro-ph/0210394, Eq. 13):
///
/// `m_R = M_Q + DM(z) + K_{QR}(z)`
///
/// `K_{QR}(z) = -2.5 * log10[ (1 + z) * (∫ S_ν(ν_o(1+z)) R_R(λ) dλ/λ / ∫ R_R(λ) dλ/λ)
///                                    / (∫ S_ν(ν_e)     R_Q(λ) dλ/λ / ∫ R_Q(λ) dλ/λ) ]`
///
/// Note both the `(1 + z)` multiplication factor from rest-to-observer spectral
/// bandwidth compression `F_ν(ν_o) = (1 + z) L_ν((1 + z)ν_o) / (4π d_L²)` and the
/// `dν / ν = dλ / λ` AB photon-counting bandpass weight (Oke & Gunn 1983; Fukugita et al. 1996).
pub fn k_correction_cross_band<S: Sed>(
    sed: &S,
    rest_filter: &TopHatFilter,
    obs_filter: &TopHatFilter,
    z: f64,
    n_points: usize,
) -> f64 {
    let z_eff = z.max(0.0);
    let n = n_points.max(16);

    let integrate_ab_band = |filt: &TopHatFilter, z_shift: f64| -> Option<f64> {
        let l_min = filt.lambda_min_m;
        let l_max = filt.lambda_max_m;
        if !(l_min > 0.0 && l_max > l_min && l_min.is_finite() && l_max.is_finite()) {
            return None;
        }
        let dlam = (l_max - l_min) / n as f64;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..=n {
            let lam = l_min + i as f64 * dlam;
            let nu_eval = (C_LIGHT / lam) * (1.0 + z_shift);
            let s = sed.spectral_radiance(nu_eval);
            let w = if i == 0 || i == n { 0.5 } else { 1.0 };
            let inv_lam = 1.0 / lam;
            num += w * s * inv_lam;
            den += w * inv_lam;
        }
        if num > 0.0 && den > 0.0 && num.is_finite() {
            Some(num / den)
        } else {
            None
        }
    };

    let (Some(f_obs_norm), Some(f_rest_norm)) = (
        integrate_ab_band(obs_filter, z_eff),
        integrate_ab_band(rest_filter, 0.0),
    ) else {
        return -2.5 * (1.0 + z_eff).log10();
    };

    -2.5 * ((1.0 + z_eff) * f_obs_norm / f_rest_norm).log10()
}

/// Single-band AB broadband K-correction `K_{RR}(z)` for an SED observed through `filter` at redshift `z`
/// (Hogg et al. 2002, Eq. 13 with `Q = R`).
pub fn k_correction<S: Sed>(
    sed: &S,
    filter: &TopHatFilter,
    z: f64,
    n_points: usize,
) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    k_correction_cross_band(sed, filter, filter, z, n_points)
}

/// Convenience: cross-band blackbody K-correction from `rest_band` (`Q`) to `obs_band` (`R`).
pub fn k_correction_blackbody_cross_band(
    temperature_k: f64,
    rest_band: &BandConfig,
    obs_band: &BandConfig,
    z: f64,
) -> f64 {
    let sed = BlackbodySed { temperature_k };
    let rest_f = TopHatFilter::from_band_config(rest_band);
    let obs_f = TopHatFilter::from_band_config(obs_band);
    k_correction_cross_band(&sed, &rest_f, &obs_f, z, 200)
}

/// Convenience: blackbody K-correction through a [`BandConfig`].
pub fn k_correction_blackbody(temperature_k: f64, band: &BandConfig, z: f64) -> f64 {
    let sed = BlackbodySed { temperature_k };
    let filter = TopHatFilter::from_band_config(band);
    k_correction(&sed, &filter, z, 200)
}

/// Convenience: blackbody K-correction through a named band of an instrument.
pub fn k_correction_blackbody_named(
    temperature_k: f64,
    instrument: &crate::instrument::InstrumentConfig,
    band_name: &str,
    z: f64,
) -> Option<f64> {
    instrument
        .bands
        .get(band_name)
        .map(|band| k_correction_blackbody(temperature_k, band, z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_k_correction_zero_redshift() {
        let sed = BlackbodySed {
            temperature_k: 30000.0,
        };
        let filter = TopHatFilter::from_nm(400.0, 552.0);
        let k = k_correction(&sed, &filter, 0.0, 200);
        assert!(k.abs() < 1e-10, "K(z=0) should be 0, got {}", k);
    }

    #[test]
    fn test_k_correction_blackbody_g_band() {
        // Exact Hogg et al. (2002, Eq. 13) AB photon-weighted K_{gg}(z=0.5, T=30,000 K)
        // through LSST g-band (400-552 nm): K ≈ -0.980 mag.
        let sed = BlackbodySed {
            temperature_k: 30000.0,
        };
        let filter = TopHatFilter::from_nm(400.0, 552.0);
        let k = k_correction(&sed, &filter, 0.5, 200);
        assert!(
            (k - (-0.9801)).abs() < 0.01,
            "K(z=0.5, T=30kK, g) = {:.4}, expected -0.9801",
            k
        );
    }

    #[test]
    fn test_k_correction_blackbody_z1() {
        // Exact Hogg et al. (2002, Eq. 13) AB photon-weighted K_{gg}(z=1.0, T=30,000 K)
        // through LSST g-band (400-552 nm): K ≈ -1.556 mag.
        let sed = BlackbodySed {
            temperature_k: 30000.0,
        };
        let filter = TopHatFilter::from_nm(400.0, 552.0);
        let k = k_correction(&sed, &filter, 1.0, 200);
        assert!(
            (k - (-1.5563)).abs() < 0.01,
            "K(z=1.0, T=30kK, g) = {:.4}, expected -1.5563",
            k
        );
    }

    #[test]
    fn test_k_correction_power_law() {
        // For F_nu proportional to nu^alpha, Hogg et al. (2002, Eq. 13) yields the exact
        // closed-form identity K(z) = -2.5 * (1 + alpha) * log10(1 + z):
        //   alpha =  0 (flat F_nu AB reference): K = -2.5 * log10(1 + z)
        //   alpha = -1 (nu * F_nu = const):      K =  0.0
        //   alpha = -2 (flat F_lambda):          K = +2.5 * log10(1 + z)
        let filter = TopHatFilter::from_nm(400.0, 700.0);
        let z = 1.0;
        for &alpha in &[0.0, -1.0, -2.0, 0.7] {
            let sed = PowerLawSed {
                spectral_index: alpha,
            };
            let k = k_correction(&sed, &filter, z, 200);
            let k_expected = -2.5 * (1.0 + alpha) * (1.0 + z).log10();
            assert!(
                (k - k_expected).abs() < 1e-10,
                "alpha={alpha}: K = {:.6}, expected {:.6}",
                k,
                k_expected
            );
        }
    }

    #[test]
    fn test_k_correction_cross_band_g_to_roman_f129() {
        // At z = 0, a hot 30,000 K Rayleigh-Jeans blackbody is ~+1.786 mag fainter in NIR F129
        // (1131-1454 nm) than in rest-frame g (400-552 nm); at z = 2.0, rest-frame ~430 nm shifts
        // directly into F129 with (1+z)=3 bandwidth boost, yielding K_{g,F129}(z=2) ≈ -1.331 mag.
        let sed = BlackbodySed {
            temperature_k: 30000.0,
        };
        let g_filt = TopHatFilter::from_nm(400.0, 552.0);
        let f129 = TopHatFilter::from_nm(1131.0, 1454.0);
        let k_z0 = k_correction_cross_band(&sed, &g_filt, &f129, 0.0, 400);
        let k_z2 = k_correction_cross_band(&sed, &g_filt, &f129, 2.0, 400);
        assert!((k_z0 - 1.7860).abs() < 0.01, "K_{{g,F129}}(z=0) = {k_z0:.4}");
        assert!((k_z2 - (-1.3306)).abs() < 0.01, "K_{{g,F129}}(z=2) = {k_z2:.4}");
    }

    #[test]
    fn test_k_correction_from_band_config() {
        let band = BandConfig {
            central_wavelength_nm: 482.0,
            width_nm: 140.0,
            typical_seeing_arcsec: 0.87,
            single_visit_depth: 25.0,
            sky_brightness: 22.24,
        };
        let k = k_correction_blackbody(30000.0, &band, 0.5);
        assert!((k - (-0.98)).abs() < 0.05, "K should match g-band Hogg+2002 value, got {}", k);
    }

    #[test]
    fn test_k_correction_hot_vs_cool() {
        // Hotter BB should have more negative K (more brightening) because
        // more UV flux gets redshifted into the optical
        let filter = TopHatFilter::from_nm(400.0, 552.0);
        let k_hot = k_correction(
            &BlackbodySed {
                temperature_k: 40000.0,
            },
            &filter,
            1.0,
            200,
        );
        let k_cool = k_correction(
            &BlackbodySed {
                temperature_k: 10000.0,
            },
            &filter,
            1.0,
            200,
        );
        assert!(
            k_hot < k_cool,
            "Hot BB K={:.3} should be less than cool BB K={:.3}",
            k_hot,
            k_cool
        );
    }
}
