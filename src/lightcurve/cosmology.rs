use crate::types::Cosmology;

/// Speed of light in km/s.
const C_KMS: f64 = 299792.458;

impl Cosmology {
    /// Hubble parameter H(z) in km/s/Mpc for flat LCDM.
    pub fn hubble(&self, z: f64) -> f64 {
        let h0 = self.h * 100.0; // km/s/Mpc
        let z1 = 1.0 + z;
        h0 * (self.omega_m * z1.powi(3) + self.omega_lambda).sqrt()
    }

    /// Comoving distance in Mpc via numerical integration (Simpson's rule).
    pub fn comoving_distance(&self, z: f64) -> f64 {
        if z <= 0.0 {
            return 0.0;
        }
        let n = 1000;
        let dz = z / n as f64;
        let h0 = self.h * 100.0;

        let integrand = |zp: f64| -> f64 {
            let z1 = 1.0 + zp;
            1.0 / (self.omega_m * z1.powi(3) + self.omega_lambda).sqrt()
        };

        // Simpson's rule.
        let mut sum = integrand(0.0) + integrand(z);
        for i in 1..n {
            let zp = i as f64 * dz;
            let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
            sum += weight * integrand(zp);
        }
        sum * dz / 3.0 * C_KMS / h0
    }

    /// Luminosity distance in Mpc.
    pub fn luminosity_distance(&self, z: f64) -> f64 {
        self.comoving_distance(z) * (1.0 + z)
    }

    /// Distance modulus mu = 5 * log10(d_L / 10pc).
    pub fn distance_modulus(&self, z: f64) -> f64 {
        let d_l_mpc = self.luminosity_distance(z);
        let d_l_pc = d_l_mpc * 1e6;
        5.0 * (d_l_pc / 10.0).log10()
    }

    /// Differential comoving volume element dV/dz and comoving distance `(dv_dz, d_c)`.
    pub fn dv_dz_with_dc(&self, z: f64) -> (f64, f64) {
        let d_c = self.comoving_distance(z); // Mpc
        let h_z = self.hubble(z); // km/s/Mpc
        let d_c_gpc = d_c / 1000.0;
        // dV/dz/dOmega = (c/H(z)) * d_c^2
        // c/H(z) is in Mpc, so convert to Gpc by dividing by 1000.
        let c_over_h_gpc = C_KMS / h_z / 1000.0;
        (c_over_h_gpc * d_c_gpc * d_c_gpc, d_c)
    }

    /// Differential comoving volume element dV/dz in Gpc^3/sr.
    pub fn dv_dz(&self, z: f64) -> f64 {
        self.dv_dz_with_dc(z).0
    }

    /// Invert luminosity_distance to find redshift from distance (bisection).
    pub fn redshift_from_distance(&self, d_l_mpc: f64) -> f64 {
        if d_l_mpc <= 0.0 {
            return 0.0;
        }
        let mut z_lo = 0.0;
        let mut z_hi = 20.0;
        for _ in 0..100 {
            let z_mid = (z_lo + z_hi) / 2.0;
            if self.luminosity_distance(z_mid) < d_l_mpc {
                z_lo = z_mid;
            } else {
                z_hi = z_mid;
            }
        }
        (z_lo + z_hi) / 2.0
    }

    /// Comoving volume out to redshift z in Gpc^3 (full sky).
    pub fn comoving_volume(&self, z: f64) -> f64 {
        let d_c = self.comoving_distance(z) / 1000.0; // Gpc
        4.0 / 3.0 * std::f64::consts::PI * d_c.powi(3)
    }
}

/// Embedded ICRS NESTED HEALPix NSIDE=64 (`49,152` pixels) Planck HFI R1.20 thermal dust
/// `E(B-V)` lookup table calibrated to Schlegel, Finkbeiner & Davis (1998, ApJ 500, 525;
/// Planck Collaboration XI 2014, A&A 571, A11), area-averaged over 256 NSIDE=1024 sub-pixels
/// per NSIDE=64 cell and log-quantized (`u16` little-endian, `E0 = 0.05` mag, `Emax = 100.0` mag).
const PLANCK_EBV_NSIDE64_ICRS: &[u8; 12 * 64 * 64 * 2] =
    include_bytes!("../../python/survey_sim/data/planck_ebv_nside64_icrs.bin");
const PLANCK_EBV_E0: f64 = 0.05;
const PLANCK_EBV_EMAX: f64 = 100.0;

/// Schlafly & Finkbeiner (2011, ApJ 737, 103, Table 6) Landolt V-band conversion
/// `A_V / E(B-V)_SFD = 2.742` for `R_V = 3.1`.
pub const SF11_AV_PER_SFD_EBV: f64 = 2.742;

/// Look up SFD-calibrated Galactic color excess `E(B - V)` (mag) at ICRS `(ra_deg, dec_deg)`
/// from the embedded Planck thermal dust map (`NSIDE = 64` nested HEALPix).
pub fn planck_sfd_ebv(ra_deg: f64, dec_deg: f64) -> f64 {
    let lon_rad = ra_deg
        .rem_euclid(360.0)
        .to_radians()
        .clamp(0.0, std::f64::consts::TAU - 1e-15);
    let lat_rad = dec_deg
        .to_radians()
        .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
    let ipix = cdshealpix::nested::hash(6, lon_rad, lat_rad) as usize;
    let q = u16::from_le_bytes([
        PLANCK_EBV_NSIDE64_ICRS[2 * ipix],
        PLANCK_EBV_NSIDE64_ICRS[2 * ipix + 1],
    ]) as f64;
    let log_scale = (1.0 + PLANCK_EBV_EMAX / PLANCK_EBV_E0).ln() / 65535.0;
    PLANCK_EBV_E0 * (q * log_scale).exp_m1()
}

/// Sky-dependent Milky Way V-band extinction `A_V` (mag) at ICRS `(ra_deg, dec_deg)`
/// using the Planck/SFD98 dust map with Schlafly & Finkbeiner (2011, Table 6) recalibration.
pub fn mw_extinction_av(ra_deg: f64, dec_deg: f64) -> f64 {
    SF11_AV_PER_SFD_EBV * planck_sfd_ebv(ra_deg, dec_deg)
}

/// Effective central wavelength (Angstroms) for common UV/optical/NIR survey passbands.
pub fn band_effective_wavelength_angstrom(band: &str) -> Option<f64> {
    match band {
        "FUV" | "galex_fuv" => Some(1539.0),
        "NUV" | "ultrasat" | "galex_nuv" => Some(2500.0),
        "u" | "U" | "lsstu" | "sdssu" | "bessellux" => Some(3671.0),
        "B" | "bessellb" => Some(4361.0),
        "g" | "ztfg" | "lsstg" | "sdssg" => Some(4770.0),
        "V" | "bessellv" => Some(5495.0),
        "F062" | "R062" => Some(6200.0),
        "r" | "ztfr" | "lsstr" | "sdssr" => Some(6231.0),
        "R" | "bessellr" => Some(6407.0),
        "i" | "ztfi" | "lssti" | "sdssi" => Some(7625.0),
        "I" | "besselli" => Some(7980.0),
        "z" | "lsstz" | "sdssz" => Some(8691.0),
        "F087" | "Z087" => Some(8700.0),
        "y" | "Y" | "lssty" => Some(9712.0),
        "F106" | "Y106" => Some(10600.0),
        "J" | "2massj" => Some(12350.0),
        "F129" | "J129" => Some(12900.0),
        "F146" | "W146" => Some(14600.0),
        "F158" | "H158" => Some(15800.0),
        "H" | "2massh" => Some(16620.0),
        "F184" => Some(18400.0),
        "F213" | "K213" => Some(21300.0),
        "K" | "Ks" | "2massks" => Some(21590.0),
        _ => None,
    }
}

/// Cardelli, Clayton & Mathis (1989, ApJ 345, 245, Eqs. 1-4) analytical dust extinction ratio
/// `A(lambda) / A_V = a(x) + b(x) / R_V` as a function of rest-frame wavelength in Angstroms.
pub fn ccm89_a_over_av(wavelength_angstrom: f64, rv: f64) -> f64 {
    if !(wavelength_angstrom > 0.0 && wavelength_angstrom.is_finite()) {
        return 1.0;
    }
    // Inverse wavelength x = 1 / lambda_um in [0.3, 10.0] um^-1.
    let x = (1.0e4 / wavelength_angstrom).clamp(0.3, 10.0);
    let (a, b) = if x < 1.1 {
        let xp = x.powf(1.61);
        (0.574 * xp, -0.527 * xp)
    } else if x <= 3.3 {
        let y = x - 1.82;
        let y2 = y * y;
        let y3 = y2 * y;
        let y4 = y2 * y2;
        let y5 = y4 * y;
        let y6 = y3 * y3;
        let y7 = y6 * y;
        let a = 1.0 + 0.17699 * y - 0.50447 * y2 - 0.02427 * y3 + 0.72085 * y4 + 0.01979 * y5
            - 0.77530 * y6
            + 0.32999 * y7;
        let b = 1.41338 * y + 2.28305 * y2 + 1.07233 * y3 - 5.38434 * y4 - 0.62251 * y5
            + 5.30260 * y6
            - 2.09002 * y7;
        (a, b)
    } else if x <= 8.0 {
        let (fa, fb) = if x >= 5.9 {
            let dx = x - 5.9;
            let dx2 = dx * dx;
            let dx3 = dx2 * dx;
            (
                -0.04473 * dx2 - 0.009779 * dx3,
                0.2130 * dx2 + 0.1207 * dx3,
            )
        } else {
            (0.0, 0.0)
        };
        let da = x - 4.67;
        let db = x - 4.62;
        let a = 1.752 - 0.316 * x - 0.104 / (da * da + 0.341) + fa;
        let b = -3.090 + 1.825 * x + 1.206 / (db * db + 0.263) + fb;
        (a, b)
    } else {
        let dx = x - 8.0;
        let dx2 = dx * dx;
        let dx3 = dx2 * dx;
        let a = -1.073 - 0.628 * dx + 0.137 * dx2 - 0.070 * dx3;
        let b = 13.670 + 4.257 * dx - 0.420 * dx2 + 0.374 * dx3;
        (a, b)
    };
    (a + b / rv.max(0.5)).max(0.0)
}

/// Host-galaxy dust extinction `A_host(band, z)` in an observer-frame passband `band`
/// for a source at redshift `z`, evaluating Cardelli, Clayton & Mathis (1989; `R_V = 3.1`)
/// at the rest-frame wavelength `lambda_rest = lambda_obs / (1 + z)`.
pub fn host_extinction_in_band(a_v: f64, band: &str, z: f64) -> f64 {
    if a_v == 0.0 {
        return 0.0;
    }
    let lambda_obs = band_effective_wavelength_angstrom(band).unwrap_or(5495.0);
    let lambda_rest = lambda_obs / (1.0 + z.max(0.0));
    a_v * ccm89_a_over_av(lambda_rest, 3.1)
}

/// Bolometric K-correction approximation: -2.5 * log10(1+z).
pub fn k_correction_bolometric(z: f64) -> f64 {
    -2.5 * (1.0 + z).log10()
}

/// Milky Way extinction in a specific band given A_V.
/// Uses Schlafly & Finkbeiner (2011, ApJ 737, 103, Table 6, R_V = 3.1) ratios normalized
/// to Landolt V (A_V / E(B-V)_SFD = 2.742) for common Sloan/LSST/ZTF and Johnson/Bessell bands.
/// If an `InstrumentConfig` is provided, its extinction coefficients take precedence.
pub fn extinction_in_band(a_v: f64, band: &str) -> f64 {
    extinction_in_band_with_instrument(a_v, band, None)
}

/// Milky Way extinction in a specific band, optionally using instrument-defined coefficients.
pub fn extinction_in_band_with_instrument(
    a_v: f64,
    band: &str,
    instrument: Option<&crate::instrument::InstrumentConfig>,
) -> f64 {
    if let Some(inst) = instrument {
        return a_v * inst.extinction_ratio(band);
    }
    let ratio = match band {
        // UV (Cardelli+1989 R_V=3.1 extrapolation)
        "FUV" => 8.4,
        "NUV" => 8.0,
        // Optical/NIR: Schlafly & Finkbeiner (2011) Table 6 (R_V = 3.1), A_b / A_V
        // with A_V / E(B-V)_SFD = 2.742
        "u" | "lsstu" | "sdssu" => 1.546,
        "U" => 1.581,
        "g" | "ztfg" | "lsstg" | "sdssg" => 1.205,
        "B" | "bessellb" => 1.322,
        "r" | "ztfr" | "lsstr" | "sdssr" => 0.833,
        "V" | "bessellv" => 1.000,
        "i" | "ztfi" | "lssti" | "sdssi" => 0.619,
        "R" | "bessellr" => 0.791,
        "I" | "besselli" => 0.549,
        "z" | "lsstz" | "sdssz" => 0.461,
        "y" | "Y" | "lssty" => 0.388,
        "J" | "2massj" => 0.259,
        "H" | "2massh" => 0.164,
        "K" | "Ks" | "2massks" => 0.110,
        _ => band_effective_wavelength_angstrom(band)
            .map(|lam| ccm89_a_over_av(lam, 3.1))
            .unwrap_or(1.0),
    };
    a_v * ratio
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_luminosity_distance_z0() {
        let cosmo = Cosmology::default();
        let d_l = cosmo.luminosity_distance(0.0);
        assert!((d_l).abs() < 1e-10);
    }

    #[test]
    fn test_luminosity_distance_low_z() {
        let cosmo = Cosmology::default();
        // At low z, d_L ~ c*z/H0 (Hubble law).
        let z = 0.01;
        let d_l = cosmo.luminosity_distance(z);
        let h0 = cosmo.h * 100.0;
        let d_hubble = C_KMS * z / h0;
        // Should agree to ~1% at z=0.01.
        assert!((d_l - d_hubble).abs() / d_hubble < 0.01);
    }

    #[test]
    fn test_distance_modulus_known() {
        let cosmo = Cosmology::default();
        // At z=0.1, d_L ~ 460 Mpc -> mu ~ 38.3
        let mu = cosmo.distance_modulus(0.1);
        assert!(mu > 38.0 && mu < 39.0);
    }

    #[test]
    fn test_k_correction() {
        assert!((k_correction_bolometric(0.0)).abs() < 1e-10);
        // At z=1, k = -2.5*log10(2) ~ -0.753
        let k = k_correction_bolometric(1.0);
        assert!((k - (-0.7526)).abs() < 0.01);
    }

    #[test]
    fn test_comoving_volume() {
        let cosmo = Cosmology::default();
        let v = cosmo.comoving_volume(0.3);
        // Should be ~10 Gpc^3 at z=0.3.
        assert!(v > 5.0 && v < 20.0);
    }

    #[test]
    fn test_dv_dz_consistency() {
        // Verify dV/dz integrates to V(z) = (4/3)π d_c³.
        // ∫₀^z dV/dz' dΩ dz' = 4π ∫₀^z dV/dz'/dΩ dz' should equal V(z).
        let cosmo = Cosmology::default();
        let z_max = 0.3;
        let n = 1000;
        let dz = z_max / n as f64;

        // Trapezoidal integration of 4π × dV/dz/dΩ.
        let mut integral = 0.0;
        for i in 0..n {
            let z0 = i as f64 * dz;
            let z1 = (i + 1) as f64 * dz;
            integral += 0.5 * (cosmo.dv_dz(z0) + cosmo.dv_dz(z1)) * dz;
        }
        let v_integrated = integral * 4.0 * std::f64::consts::PI;
        let v_analytic = cosmo.comoving_volume(z_max);

        let rel_err = (v_integrated - v_analytic).abs() / v_analytic;
        assert!(
            rel_err < 0.01,
            "dV/dz integral ({:.4}) vs comoving_volume ({:.4}): {:.2}% error",
            v_integrated, v_analytic, rel_err * 100.0
        );
    }

    #[test]
    fn test_planck_mw_extinction_poles_vs_galactic_plane() {
        // North & South Galactic Poles should have very low reddening (E(B-V) ~ 0.01-0.025 mag).
        let ebv_ngp = planck_sfd_ebv(192.85948, 27.12825);
        let ebv_sgp = planck_sfd_ebv(12.85948, -27.12825);
        assert!(
            ebv_ngp > 0.003 && ebv_ngp < 0.04,
            "NGP E(B-V)={ebv_ngp} outside expected low-dust range"
        );
        assert!(
            ebv_sgp > 0.003 && ebv_sgp < 0.04,
            "SGP E(B-V)={ebv_sgp} outside expected low-dust range"
        );
        assert!((mw_extinction_av(192.85948, 27.12825) - 2.742 * ebv_ngp).abs() < 1e-12);

        // Galactic Center & inner plane must show strong dust extinction (A_V >> 3 mag).
        let av_gc = mw_extinction_av(266.40500, -28.93617);
        let av_anticenter = mw_extinction_av(86.40500, 28.93617);
        assert!(av_gc > 5.0, "Galactic Center A_V={av_gc} should exceed 5 mag");
        assert!(
            av_anticenter > 1.0,
            "Galactic Anticenter A_V={av_anticenter} should exceed 1 mag"
        );

        // RA wraparound symmetry: -15 deg == 345 deg.
        assert!((mw_extinction_av(-15.0, 12.0) - mw_extinction_av(345.0, 12.0)).abs() < 1e-12);
    }

    #[test]
    fn test_ccm89_rest_frame_host_extinction() {
        // V-band (5495 A -> x = 1.82 um^-1) has exact CCM89 normalization A(V)/A_V = 1.0.
        let v_ratio = ccm89_a_over_av(1.0e4 / 1.82, 3.1);
        assert!((v_ratio - 1.0).abs() < 1e-6, "CCM89 V ratio = {v_ratio}");

        // Wavelength monotonicity across u > g > r > i > z > y > J > H > K.
        let bands = ["u", "g", "r", "i", "z", "y", "J", "H", "K"];
        for pair in bands.windows(2) {
            let a0 = host_extinction_in_band(1.0, pair[0], 0.0);
            let a1 = host_extinction_in_band(1.0, pair[1], 0.0);
            assert!(
                a0 > a1,
                "Expected A({})={a0:.4} > A({})={a1:.4}",
                pair[0],
                pair[1]
            );
        }

        // At z = 0.5, observer g-band (4770 A) probes rest-frame 3180 A (near-UV),
        // producing substantially stronger host dust attenuation than at z = 0.
        let a_g_z0 = host_extinction_in_band(0.5, "g", 0.0);
        let a_g_z05 = host_extinction_in_band(0.5, "g", 0.5);
        assert!(
            a_g_z05 > a_g_z0 + 0.15,
            "Expected rest-frame UV boost at z=0.5: A_g(z=0.5)={a_g_z05:.4} vs A_g(z=0)={a_g_z0:.4}"
        );
    }
}
