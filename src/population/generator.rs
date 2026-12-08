use std::collections::HashMap;


use crate::types::{Cosmology, SkyCoord, TransientInstance, TransientType};

use super::distributions::{self, *};
use super::PopulationGenerator;
use crate::lightcurve::cosmology::mw_extinction_av;
use crate::lightcurve::parametric::{
    bazin_taus_from_half_times, piro2021_diffusion_time_days, piro2021_r_band_half_times,
    villar_beta_capped, villar_t0_for_onset, villar_tau_rise_for_peak_time, VILLAR_ONSET_FRACTION,
};

/// Rest-frame LSST r light-curve shapes of SALT3 (Kenworthy et al. 2021; `salt3` in sncosmo,
/// c = 0) on a grid in x1, fitted with lightcurve-fitting's Bazin and Villar shapes in log flux
/// over the points above 2% of peak, phases -20 to +80 d from B maximum, with the template start
/// taken as the explosion. Columns: x1, Bazin (trise, tfall), Villar (tau_rise, tau_fall, gamma);
/// the Villar plateau slope fits to zero at every x1. The Villar fits are made by continuation in
/// x1, so the parameters vary smoothly and can be interpolated. RMS residuals: Villar 0.07-0.18
/// mag, Bazin 0.08-0.19 mag (largest at the x1 = -3 and +3 ends, where the secondary r-band
/// maximum is strongest).
const SALT3_R_SHAPES: [[f64; 6]; 13] = [
    [-3.0, 2.002, 17.20, 1.846, 16.75, 10.77],
    [-2.5, 2.151, 18.46, 2.048, 18.06, 10.52],
    [-2.0, 2.278, 19.73, 2.209, 19.34, 10.53],
    [-1.5, 2.383, 21.04, 2.318, 20.63, 10.79],
    [-1.0, 2.508, 22.32, 2.427, 21.92, 11.01],
    [-0.5, 2.532, 23.79, 2.415, 23.25, 11.79],
    [0.0, 2.559, 25.28, 2.399, 24.60, 12.48],
    [0.5, 2.543, 26.91, 2.338, 26.00, 13.30],
    [1.0, 2.576, 28.46, 2.329, 27.41, 13.79],
    [1.5, 2.492, 30.37, 2.208, 28.89, 14.70],
    [2.0, 2.481, 32.13, 2.166, 30.39, 15.20],
    [2.5, 2.334, 34.42, 2.012, 31.97, 16.10],
    [3.0, 2.290, 36.42, 1.957, 33.57, 16.52],
];

/// SALT3 shape for stretch `x1` (linear interpolation, clamped to [-3, 3]):
/// (Bazin trise, Bazin tfall, Villar tau_rise, Villar tau_fall, Villar gamma).
fn salt3_r_shape(x1: f64) -> (f64, f64, f64, f64, f64) {
    let x = x1.clamp(-3.0, 3.0);
    let i = (((x + 3.0) / 0.5).floor() as usize).min(SALT3_R_SHAPES.len() - 2);
    let (a, b) = (&SALT3_R_SHAPES[i], &SALT3_R_SHAPES[i + 1]);
    let w = (x - a[0]) / (b[0] - a[0]);
    let lerp = |k: usize| a[k] + w * (b[k] - a[k]);
    (lerp(1), lerp(2), lerp(3), lerp(4), lerp(5))
}

/// Villar shapes of stripped-envelope SN templates (Vincenzi et al. 2019; `v19-*` in sncosmo),
/// rest-frame LSST r, fitted as for `SALT3_R_SHAPES` with the template start (about 19.5 d
/// before peak) taken as the explosion. Columns: beta, gamma, t0, tau_rise, tau_fall; RMS
/// residuals 0.09-0.10 mag. Rows: SN 2007Y (Ib), SN 2008D (Ib), SN 2007gr (Ic).
const IBC_V19_VILLAR: [[f64; 5]; 3] = [
    [0.02382, 28.53, 10.16, 2.964, 64.37],
    [0.02286, 32.40, 10.43, 5.095, 52.81],
    [0.02334, 34.38, 9.195, 2.449, 57.27],
];

/// Stores the Villar keys `tau_rise`, `tau_fall`, `gamma`, `beta` for a population that quotes
/// a rise time to peak (`t_rise`, explosion to peak), an exponential decline time (`t_fall`), a
/// plateau duration and a plateau slope. The slope is capped as in `villar_beta_capped` and the
/// sigmoid e-folding time is solved so the light curve peaks `t_rise` days after explosion.
fn insert_villar_from_rise_time(params: &mut HashMap<String, f64>, t_rise: f64, t_fall: f64, gamma: f64, beta: f64) {
    let beta = villar_beta_capped(beta, gamma);
    params.insert("tau_rise".to_string(), villar_tau_rise_for_peak_time(t_rise, beta, gamma, t_fall));
    params.insert("tau_fall".to_string(), t_fall);
    params.insert("gamma".to_string(), gamma);
    params.insert("beta".to_string(), beta);
}

/// Kilonova population generator.
pub struct KilonovaPopulation {
    /// Volumetric rate in Gpc^-3 yr^-1.
    pub rate: f64,
    /// Maximum redshift.
    pub z_max: f64,
    /// Peak absolute magnitude (default: -16.0).
    pub peak_abs_mag: f64,
    /// MJD range for explosion times.
    pub mjd_min: f64,
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
    /// Truncated-Gaussian BNS/sGRB host-galaxy dust prior `A_V` (Fong et al. 2015, 2022; Nugent et al. 2022).
    pub host_av_mean: f64,
    pub host_av_std: f64,
    pub host_av_max: f64,
}

impl KilonovaPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
            host_av_mean: 0.05,
            host_av_std: 0.15,
            host_av_max: 1.5,
        }
    }

    pub fn with_host_extinction(mut self, mean_av: f64, std_av: f64, max_av: f64) -> Self {
        self.host_av_mean = mean_av;
        self.host_av_std = std_av;
        self.host_av_max = max_av;
        self
    }
}

impl PopulationGenerator for KilonovaPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            // Metzger KN model parameters: ejecta mass, velocity, opacity.
            let mut params = HashMap::new();
            params.insert("mej".to_string(), sample_log_uniform(0.001, 0.1, rng));
            params.insert("vej".to_string(), sample_gaussian_clamped(0.2, 0.05, 0.05, 0.5, rng));
            params.insert("kappa".to_string(), sample_log_uniform(0.5, 30.0, rng));

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag,
                    1.0,
                    self.peak_abs_mag - 3.0,
                    self.peak_abs_mag + 3.0,
                    rng,
                ),
                transient_type: TransientType::Kilonova,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: if self.host_av_max <= 0.0 {
                    0.0
                } else {
                    sample_gaussian_clamped(
                        self.host_av_mean,
                        self.host_av_std,
                        0.0,
                        self.host_av_max,
                        rng,
                    )
                },
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::Kilonova
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Metzger 1-zone kilonova population with fixed physical parameters.
///
/// Only redshift, sky position, explosion time, and extinction are randomized.
/// The Metzger model computes per-band magnitudes via blackbody emission.
pub struct FixedMetzgerKilonovaPopulation {
    pub rate: f64,
    pub z_max: f64,
    pub mjd_min: f64,
    pub mjd_max: f64,
    pub cosmology: Cosmology,
    pub mej: f64,
    pub vej: f64,
    pub kappa: f64,
    pub host_av_mean: f64,
    pub host_av_std: f64,
    pub host_av_max: f64,
}

impl FixedMetzgerKilonovaPopulation {
    pub fn new(
        rate: f64, z_max: f64, mjd_min: f64, mjd_max: f64,
        mej: f64, vej: f64, kappa: f64,
    ) -> Self {
        Self {
            rate, z_max, mjd_min, mjd_max,
            cosmology: Cosmology::default(),
            mej, vej, kappa,
            host_av_mean: 0.05,
            host_av_std: 0.15,
            host_av_max: 1.5,
        }
    }

    pub fn with_host_extinction(mut self, mean_av: f64, std_av: f64, max_av: f64) -> Self {
        self.host_av_mean = mean_av;
        self.host_av_std = std_av;
        self.host_av_max = max_av;
        self
    }
}

impl PopulationGenerator for FixedMetzgerKilonovaPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let mut params = HashMap::new();
            params.insert("mej".to_string(), self.mej);
            params.insert("vej".to_string(), self.vej);
            params.insert("kappa".to_string(), self.kappa);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: 0.0, // Not used — Metzger computes physical magnitudes.
                transient_type: TransientType::Kilonova,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: if self.host_av_max <= 0.0 {
                    0.0
                } else {
                    sample_gaussian_clamped(
                        self.host_av_mean,
                        self.host_av_std,
                        0.0,
                        self.host_av_max,
                        rng,
                    )
                },
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::Kilonova
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Bu2026 two-component kilonova population generator (for fiesta surrogate).
pub struct Bu2026KilonovaPopulation {
    /// Volumetric rate in Gpc^-3 yr^-1.
    pub rate: f64,
    /// Maximum redshift.
    pub z_max: f64,
    /// MJD range for explosion times.
    pub mjd_min: f64,
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
    /// Truncated-Gaussian BNS/sGRB host-galaxy dust prior `A_V` (Fong et al. 2015, 2022; Nugent et al. 2022).
    pub host_av_mean: f64,
    pub host_av_std: f64,
    pub host_av_max: f64,
}

impl Bu2026KilonovaPopulation {
    pub fn new(rate: f64, z_max: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
            host_av_mean: 0.05,
            host_av_std: 0.15,
            host_av_max: 1.5,
        }
    }

    pub fn with_host_extinction(mut self, mean_av: f64, std_av: f64, max_av: f64) -> Self {
        self.host_av_mean = mean_av;
        self.host_av_std = std_av;
        self.host_av_max = max_av;
        self
    }
}

impl PopulationGenerator for Bu2026KilonovaPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        use rand::Rng;

        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            // Bu2026 training bounds (two-component ejecta + viewing angle).
            let mut params = HashMap::new();
            params.insert("log10_mej_dyn".to_string(), rng.random::<f64>() * (-1.3 - -4.0) + -4.0);
            params.insert("v_ej_dyn".to_string(), rng.random::<f64>() * (0.35 - 0.12) + 0.12);
            params.insert("Ye_dyn".to_string(), rng.random::<f64>() * (0.35 - 0.15) + 0.15);
            params.insert("log10_mej_wind".to_string(), rng.random::<f64>() * (-0.56 - -4.0) + -4.0);
            params.insert("v_ej_wind".to_string(), rng.random::<f64>() * (0.15 - 0.05) + 0.05);
            params.insert("Ye_wind".to_string(), rng.random::<f64>() * (0.4 - 0.2) + 0.2);
            // Uniform in cos(inclination): cos(i) ~ U(0, 1) => i = arccos(U(0,1)).
            params.insert(
                "inclination_EM".to_string(),
                rng.random::<f64>().acos(),
            );

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                // Bu2026 computes physical magnitudes; set placeholder.
                peak_abs_mag: 0.0,
                transient_type: TransientType::Kilonova,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: if self.host_av_max <= 0.0 {
                    0.0
                } else {
                    sample_gaussian_clamped(
                        self.host_av_mean,
                        self.host_av_std,
                        0.0,
                        self.host_av_max,
                        rng,
                    )
                },
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::Kilonova
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Bu2026 kilonova population with fixed physical parameters.
///
/// Only redshift, sky position, explosion time, and extinction are randomized.
/// If `vary_inclination` is true, inclination is drawn as uniform in cos(iota)
/// instead of using the fixed value.
pub struct FixedBu2026KilonovaPopulation {
    pub rate: f64,
    pub z_max: f64,
    pub mjd_min: f64,
    pub mjd_max: f64,
    pub cosmology: Cosmology,
    // Fixed Bu2026 parameters.
    pub log10_mej_dyn: f64,
    pub v_ej_dyn: f64,
    pub ye_dyn: f64,
    pub log10_mej_wind: f64,
    pub v_ej_wind: f64,
    pub ye_wind: f64,
    pub inclination_em: f64,
    pub vary_inclination: bool,
    pub host_av_mean: f64,
    pub host_av_std: f64,
    pub host_av_max: f64,
}

impl FixedBu2026KilonovaPopulation {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rate: f64, z_max: f64, mjd_min: f64, mjd_max: f64,
        log10_mej_dyn: f64, v_ej_dyn: f64, ye_dyn: f64,
        log10_mej_wind: f64, v_ej_wind: f64, ye_wind: f64,
        inclination_em: f64,
    ) -> Self {
        Self {
            rate, z_max, mjd_min, mjd_max,
            cosmology: Cosmology::default(),
            log10_mej_dyn, v_ej_dyn, ye_dyn,
            log10_mej_wind, v_ej_wind, ye_wind,
            inclination_em,
            vary_inclination: false,
            host_av_mean: 0.05,
            host_av_std: 0.15,
            host_av_max: 1.5,
        }
    }

    pub fn with_host_extinction(mut self, mean_av: f64, std_av: f64, max_av: f64) -> Self {
        self.host_av_mean = mean_av;
        self.host_av_std = std_av;
        self.host_av_max = max_av;
        self
    }
}

impl PopulationGenerator for FixedBu2026KilonovaPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        use rand::Rng;

        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            // If vary_inclination, draw uniform in cos(iota): iota = arccos(U(0,1)).
            let inclination = if self.vary_inclination {
                rng.random::<f64>().acos()
            } else {
                self.inclination_em
            };

            let mut params = HashMap::new();
            params.insert("log10_mej_dyn".to_string(), self.log10_mej_dyn);
            params.insert("v_ej_dyn".to_string(), self.v_ej_dyn);
            params.insert("Ye_dyn".to_string(), self.ye_dyn);
            params.insert("log10_mej_wind".to_string(), self.log10_mej_wind);
            params.insert("v_ej_wind".to_string(), self.v_ej_wind);
            params.insert("Ye_wind".to_string(), self.ye_wind);
            params.insert("inclination_EM".to_string(), inclination);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: 0.0,
                transient_type: TransientType::Kilonova,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: if self.host_av_max <= 0.0 {
                    0.0
                } else {
                    sample_gaussian_clamped(
                        self.host_av_mean,
                        self.host_av_std,
                        0.0,
                        self.host_av_max,
                        rng,
                    )
                },
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::Kilonova
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Type Ia Supernova population generator.
pub struct SupernovaIaPopulation {
    pub rate: f64,
    pub z_max: f64,
    pub peak_abs_mag: f64,
    pub mjd_min: f64,
    pub mjd_max: f64,
    pub cosmology: Cosmology,
}

impl SupernovaIaPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }
}

impl PopulationGenerator for SupernovaIaPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let mut params = HashMap::new();
            // Stretch and color (SALT2-like).
            let x1 = sample_gaussian_clamped(0.0, 1.0, -3.0, 3.0, rng);
            params.insert("x1".to_string(), x1);
            params.insert("c".to_string(), sample_gaussian_clamped(0.0, 0.1, -0.3, 0.3, rng));
            // Light-curve shape for the stretch, for both ParametricModel shapes an SN Ia is
            // evaluated with: Bazin (the default for this type) and Villar. Without these keys
            // every SN Ia got the generic Bazin defaults, or the SN II plateau defaults under
            // Villar. No t0 is stored, so each model starts at its onset convention.
            let (trise, tfall, tau_rise, tau_fall, gamma) = salt3_r_shape(x1);
            params.insert("trise".to_string(), trise);
            params.insert("tfall".to_string(), tfall);
            params.insert("tau_rise".to_string(), tau_rise);
            params.insert("tau_fall".to_string(), tau_fall);
            params.insert("gamma".to_string(), gamma);
            params.insert("beta".to_string(), 0.0);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag,
                    0.15,
                    self.peak_abs_mag - 1.0,
                    self.peak_abs_mag + 1.0,
                    rng,
                ),
                transient_type: TransientType::SupernovaIa,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.2, 0.3, 0.0, 3.0, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::SupernovaIa
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Type II Supernova population generator.
pub struct SupernovaIIPopulation {
    pub rate: f64,
    pub z_max: f64,
    pub peak_abs_mag: f64,
    pub mjd_min: f64,
    pub mjd_max: f64,
    pub cosmology: Cosmology,
}

impl SupernovaIIPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }
}

impl PopulationGenerator for SupernovaIIPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            // Villar model parameters from superphot+ priors (Kenworthy+ 2024, Table 2; Villar+ 2019).
            // All log params stored as log10 (converted to ln during model evaluation).
            // In superphot+, t0 is relative to the first alert trigger rather than explosion; for
            // forward simulation from t_exp = 0, place t0 via villar_t0_for_onset so the rise
            // sigmoid starts at VILLAR_ONSET_FRACTION (1%) at explosion instead of jumping on bright.
            let mut params = HashMap::new();
            params.insert("log10_A".to_string(), sample_gaussian_clamped(0.096, 0.058, -0.3, 0.5, rng));
            params.insert("beta".to_string(), sample_gaussian_clamped(0.008, 0.004, 0.0, 0.03, rng));
            params.insert("log10_gamma".to_string(), sample_gaussian_clamped(1.43, 0.31, 0.0, 2.2, rng));
            let log10_tau_rise = sample_gaussian_clamped(0.67, 0.43, -1.5, 0.95, rng);
            let t0 = villar_t0_for_onset(10f64.powf(log10_tau_rise), VILLAR_ONSET_FRACTION);
            params.insert("t0".to_string(), t0);
            params.insert("log10_tau_rise".to_string(), log10_tau_rise);
            params.insert("log10_tau_fall".to_string(), sample_gaussian_clamped(1.53, 0.30, 0.0, 2.5, rng));
            params.insert("log10_sigma_extra".to_string(), sample_gaussian_clamped(-1.66, 0.34, -3.0, -0.8, rng));

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag,
                    0.8,
                    self.peak_abs_mag - 3.0,
                    self.peak_abs_mag + 3.0,
                    rng,
                ),
                transient_type: TransientType::SupernovaII,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.3, 0.5, 0.0, 5.0, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::SupernovaII
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Type Ibc Supernova population generator.
pub struct SupernovaIbcPopulation {
    pub rate: f64,
    pub z_max: f64,
    pub peak_abs_mag: f64,
    pub mjd_min: f64,
    pub mjd_max: f64,
    pub cosmology: Cosmology,
}

impl SupernovaIbcPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }
}

impl PopulationGenerator for SupernovaIbcPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            // Villar shape (ParametricModel's default for this type) of one of three
            // stripped-envelope templates, chosen at random. Without these keys every SN Ibc got
            // the SN II plateau defaults.
            let row = &IBC_V19_VILLAR[((sample_uniform(0.0, 1.0, rng) * IBC_V19_VILLAR.len() as f64) as usize)
                .min(IBC_V19_VILLAR.len() - 1)];
            let mut params = HashMap::new();
            for (key, value) in ["beta", "gamma", "t0", "tau_rise", "tau_fall"].iter().zip(row) {
                params.insert(key.to_string(), *value);
            }

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag,
                    0.6,
                    self.peak_abs_mag - 2.0,
                    self.peak_abs_mag + 2.0,
                    rng,
                ),
                transient_type: TransientType::SupernovaIbc,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.2, 0.3, 0.0, 3.0, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::SupernovaIbc
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Type IIb Supernova population generator with early shock cooling.
///
/// Stripped-envelope core-collapse supernovae retaining only a thin hydrogen
/// envelope ($M_\mathrm{env} \sim 0.01\text{--}0.3\,M_\odot$, $R_\mathrm{env} \sim 30\text{--}500\,R_\odot$).
/// The early shock-cooling phase produces a rapid, blue transient peak lasting
/// 1–5 days that serves as a primary false positive / imposter for kilonova searches
/// (Barna et al. 2025; Salafia et al. 2026).
///
/// Model parameters include Piro (2021) / FiestaEM `ShockCoolingModel` physical
/// parameters:
/// - `log10_Menv`: envelope mass $\log_{10}(M_\mathrm{env}/M_\odot)$
/// - `log10_Renv`: progenitor radius $\log_{10}(R_\mathrm{env}/R_\odot)$
/// - `log10_Ee`: shock explosion energy $\log_{10}(E_e/\mathrm{erg})$
pub struct SupernovaIIbPopulation {
    /// Volumetric rate in Gpc^-3 yr^-1 (default: 1200.0, ~12% of CCSNe).
    pub rate: f64,
    /// Maximum redshift (default: 0.15).
    pub z_max: f64,
    /// Peak absolute magnitude of early shock cooling emission (default: -16.5).
    pub peak_abs_mag: f64,
    /// MJD range for explosion times.
    pub mjd_min: f64,
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
}

impl SupernovaIIbPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }
}

impl PopulationGenerator for SupernovaIIbPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let mut params = HashMap::new();
            // Extended thin hydrogen envelope mass: 0.01 - 0.3 M_sun (log10: -2.0 to -0.5)
            params.insert("log10_Menv".to_string(), sample_log_uniform(0.01, 0.30, rng).log10());
            // Extended progenitor radius: 30 - 500 R_sun (log10: 1.48 to 2.70)
            params.insert("log10_Renv".to_string(), sample_log_uniform(30.0, 500.0, rng).log10());
            // Shock explosion energy: ~1e51 erg (log10: 50.7 to 51.3)
            params.insert(
                "log10_Ee".to_string(),
                sample_gaussian_clamped(51.0, 0.2, 50.5, 51.5, rng),
            );
            // Light-curve timescales for the Bazin shape (ParametricModel's default for this
            // type). No parametric model reads the physical keys above, so every SN IIb used to
            // get the SN II plateau defaults (a 5 d rise, a 27 d plateau and a 34 d decline)
            // instead of the 1-5 day shock-cooling peak this population describes. Take the
            // Piro (2021) diffusion time of the envelope with fiesta's constants, and the r-band
            // half-light times that fiesta's ShockCoolingModel gives for it.
            let t_d = piro2021_diffusion_time_days(
                10f64.powf(params["log10_Menv"]),
                10f64.powf(params["log10_Ee"]),
            );
            let (t_half_rise, t_half_fade) = piro2021_r_band_half_times(t_d);
            let (tau_rise, tau_fall) = bazin_taus_from_half_times(t_half_rise, t_half_fade);
            params.insert("t_diff".to_string(), t_d);
            params.insert("t_half_rise".to_string(), t_half_rise);
            params.insert("t_half_fade".to_string(), t_half_fade);
            params.insert("trise".to_string(), tau_rise);
            params.insert("tfall".to_string(), tau_fall);

            let peak_abs_mag = sample_gaussian_clamped(
                self.peak_abs_mag,
                0.8,
                self.peak_abs_mag - 2.5,
                self.peak_abs_mag + 2.5,
                rng,
            );
            let host_extinction_av = sample_gaussian_clamped(0.2, 0.3, 0.0, 3.0, rng);

            // Empirical core 56Ni/56Co diffusion parameters for two-component SN IIb light curves
            // (Lyman et al. 2016; Taddia et al. 2018; Jeffery 1999 / Valenti et al. 2008 gamma-ray
            // escape t_0; drawn after envelope/peak/host draws to preserve Bazin RNG stream).
            let m_ni_msun = sample_gaussian_clamped(0.09, 0.035, 0.025, 0.22, rng);
            let tau_m_days = sample_gaussian_clamped(14.5, 3.0, 9.0, 22.0, rng);
            let v_phot_1e9 = sample_gaussian_clamped(0.90, 0.20, 0.55, 1.40, rng);
            let t0_gamma_days = sample_gaussian_clamped(35.0, 7.0, 20.0, 55.0, rng);
            params.insert("log10_mni".to_string(), m_ni_msun.log10());
            params.insert("tau_m".to_string(), tau_m_days);
            params.insert("v_phot".to_string(), v_phot_1e9);
            params.insert("t_0".to_string(), t0_gamma_days);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag,
                transient_type: TransientType::SupernovaIIb,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av,
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::SupernovaIIb
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// TDE population generator.
///
/// When `use_luminosity_function` is true, peak absolute magnitudes are drawn
/// from the Yao et al. (2023) broken power-law luminosity function and the
/// volumetric rate is computed by integrating the LF. This ensures identical
/// population parameters for any survey — only the survey depth determines
/// which TDEs are detected.
pub struct TdePopulation {
    pub rate: f64,
    pub z_max: f64,
    pub peak_abs_mag: f64,
    pub use_luminosity_function: bool,
    /// Yao+2023 broken power-law LF: ϕ(Lg) = N0 / [(Lg/Lbk)^γ1 + (Lg/Lbk)^γ2]
    pub lf_log_lbk: f64,
    pub lf_gamma1: f64,
    pub lf_gamma2: f64,
    pub lf_n0: f64,       // Mpc^-3 yr^-1 dex^-1
    pub lf_mag_min: f64,  // brightest (most negative M_g)
    pub lf_mag_max: f64,  // faintest (least negative M_g)
    /// Whether to apply Karmen+2026 rate evolution factors: F(z) × N_BH(z) × O(z).
    pub use_rate_evolution: bool,
    /// BHMF model for rate evolution (Illustris or Shankar).
    pub bhmf_model: crate::efficiency::tde::BhmfModel,
    /// Merger enhancement E factor (median of U[10,100] = 30).
    pub evolution_e_factor: f64,
    /// Density evolution slope α (median of U[1,2] = 1.5).
    pub evolution_density_alpha: f64,
    pub mjd_min: f64,
    pub mjd_max: f64,
    pub cosmology: Cosmology,
}

/// Convert rest-frame g-band luminosity logLg (erg/s) to absolute g-band AB mag.
/// Relation: M_g = -2.5 * logLg + 88.6  (derived from νLν at ν_g = 6.3e14 Hz).
fn loglg_to_abs_mag(log_lg: f64) -> f64 {
    -2.5 * log_lg + 88.6
}

/// Evaluate the unnormalized broken power-law LF shape at logLg.
fn lf_shape(log_lg: f64, log_lbk: f64, gamma1: f64, gamma2: f64) -> f64 {
    let x = log_lg - log_lbk;
    1.0 / (10f64.powf(gamma1 * x) + 10f64.powf(gamma2 * x))
}

/// Integrate the LF over a magnitude range to get total volumetric rate.
fn integrate_lf(
    n0: f64, log_lbk: f64, gamma1: f64, gamma2: f64,
    mag_min: f64, mag_max: f64,
) -> f64 {
    // Convert mag bounds to logLg bounds.
    // mag_min (brightest) → largest logLg; mag_max (faintest) → smallest logLg
    let log_lg_min = (88.6 - mag_max) / 2.5; // faintest → smallest logLg
    let log_lg_max = (88.6 - mag_min) / 2.5; // brightest → largest logLg

    // Trapezoidal integration in logLg space.
    let n_steps = 1000;
    let d_log = (log_lg_max - log_lg_min) / n_steps as f64;
    let mut sum = 0.0;
    for i in 0..=n_steps {
        let log_lg = log_lg_min + i as f64 * d_log;
        let w = if i == 0 || i == n_steps { 0.5 } else { 1.0 };
        sum += w * lf_shape(log_lg, log_lbk, gamma1, gamma2);
    }
    n0 * sum * d_log  // Mpc^-3 yr^-1
}

impl TdePopulation {
    /// Legacy constructor: fixed rate and Gaussian peak_abs_mag.
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            use_luminosity_function: false,
            lf_log_lbk: 43.13,
            lf_gamma1: 0.26,
            lf_gamma2: 2.58,
            lf_n0: 2.87e-7,
            lf_mag_min: -24.0,
            lf_mag_max: -15.0,
            use_rate_evolution: false,
            bhmf_model: crate::efficiency::tde::BhmfModel::Illustris,
            evolution_e_factor: 30.0,
            evolution_density_alpha: 1.5,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }

    /// LF-based constructor: rate and magnitudes from Yao+2023 broken power-law LF.
    pub fn from_luminosity_function(z_max: f64, mjd_min: f64, mjd_max: f64) -> Self {
        let log_lbk = 43.13;
        let gamma1 = 0.26;
        let gamma2 = 2.58;
        let n0 = 2.87e-7; // Mpc^-3 yr^-1 dex^-1
        let mag_min = -24.0;
        let mag_max = -15.0;

        // Integrate LF to get total volumetric rate in Gpc^-3 yr^-1.
        let rate_mpc3 = integrate_lf(n0, log_lbk, gamma1, gamma2, mag_min, mag_max);
        let rate_gpc3 = rate_mpc3 * 1e9;

        Self {
            rate: rate_gpc3,
            z_max,
            peak_abs_mag: -19.5, // not used when use_luminosity_function=true
            use_luminosity_function: true,
            lf_log_lbk: log_lbk,
            lf_gamma1: gamma1,
            lf_gamma2: gamma2,
            lf_n0: n0,
            lf_mag_min: mag_min,
            lf_mag_max: mag_max,
            use_rate_evolution: false,
            bhmf_model: crate::efficiency::tde::BhmfModel::Illustris,
            evolution_e_factor: 30.0,
            evolution_density_alpha: 1.5,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }

    /// LF-based constructor with Karmen+2026 rate evolution.
    ///
    /// Applies F(z) × N_BH(z) × O(z) weighting to the redshift distribution,
    /// accounting for galaxy evolution, BHMF decline, and dust obscuration.
    pub fn from_luminosity_function_evolved(
        z_max: f64,
        bhmf_model: crate::efficiency::tde::BhmfModel,
        mjd_min: f64,
        mjd_max: f64,
    ) -> Self {
        let mut pop = Self::from_luminosity_function(z_max, mjd_min, mjd_max);
        pop.use_rate_evolution = true;
        pop.bhmf_model = bhmf_model;
        pop
    }

    /// Draw a peak absolute magnitude from the broken power-law LF via rejection sampling.
    fn sample_mag_from_lf(&self, rng: &mut dyn rand::RngCore) -> f64 {
        use rand::Rng;
        // Find the envelope (maximum of the LF shape in mag range).
        // The LF peaks at the faint end (highest mag_max → lowest logLg) since gamma1 < 1.
        let log_lg_faint = (88.6 - self.lf_mag_max) / 2.5;
        let envelope = lf_shape(log_lg_faint, self.lf_log_lbk, self.lf_gamma1, self.lf_gamma2);

        loop {
            let mag: f64 = rng.random::<f64>() * (self.lf_mag_max - self.lf_mag_min) + self.lf_mag_min;
            let log_lg = (88.6 - mag) / 2.5;
            let prob = lf_shape(log_lg, self.lf_log_lbk, self.lf_gamma1, self.lf_gamma2) / envelope;
            if rng.random::<f64>() < prob {
                return mag;
            }
        }
    }
}

impl PopulationGenerator for TdePopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let mut instances = Vec::with_capacity(n);

        // Pre-compute rejection sampling envelope.
        let (use_evolved, envelope) = if self.use_rate_evolution {
            let env = distributions::max_dvdz_evolved(
                self.z_max,
                &self.cosmology,
                &self.bhmf_model,
                self.evolution_e_factor,
                self.evolution_density_alpha,
            );
            (true, env)
        } else {
            (false, distributions::max_dvdz(self.z_max, &self.cosmology))
        };

        for _ in 0..n {
            let z = if use_evolved {
                distributions::sample_redshift_evolved(
                    self.z_max,
                    &self.cosmology,
                    &self.bhmf_model,
                    self.evolution_e_factor,
                    self.evolution_density_alpha,
                    envelope,
                    rng,
                )
            } else {
                sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng)
            };
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let mut params = HashMap::new();
            params.insert("m_bh".to_string(), sample_log_uniform(1e5, 1e8, rng));
            params.insert("m_star".to_string(), sample_gaussian_clamped(1.0, 0.5, 0.1, 10.0, rng));

            // TDE lightcurve timescale parameters (Yao et al. 2023 Table 4).
            // tau_rise: sigmoid rise timescale; t_1/2,rise ~ 1.1 × tau_rise.
            // Observed t_1/2,rise ~ 6–52 days (median ~20), so tau_rise ~ 5–47 (median ~18).
            let tau_rise = sample_gaussian_clamped(18.0, 10.0, 3.0, 60.0, rng);
            params.insert("log_tau_rise".to_string(), tau_rise.ln());

            // tau_fall: power-law decay timescale.  With alpha=5/3,
            // t_1/2,decline ~ 0.52 × tau_fall. Observed t_1/2,decline ~ 12–86 days
            // (median ~30), so tau_fall ~ 23–165 (median ~58).
            let tau_fall = sample_gaussian_clamped(58.0, 25.0, 10.0, 200.0, rng);
            params.insert("log_tau_fall".to_string(), tau_fall.ln());

            // alpha: power-law decay index. Theoretical TDE fallback = 5/3.
            let alpha = sample_gaussian_clamped(1.67, 0.3, 0.8, 3.0, rng);
            params.insert("alpha".to_string(), alpha);

            // log_a: ln(2) so that peak normalized flux ~ 1.0.
            params.insert("log_a".to_string(), 2.0_f64.ln());
            params.insert("b".to_string(), 0.0);

            // Extend per-instance phase support beyond 365 d for slow power-law TDE tails so that
            // curves decay by >= 2.5 mag before clamping to the 99.0 sentinel.
            let tde_max_phase = (7.0 * tau_rise + tau_fall * (20.0_f64.powf(1.0 / alpha) - 1.0))
                .clamp(365.0, 2190.0)
                .ceil();
            params.insert("max_phase_days".to_string(), tde_max_phase);

            let peak_mag = if self.use_luminosity_function {
                self.sample_mag_from_lf(rng)
            } else {
                sample_gaussian_clamped(
                    self.peak_abs_mag, 1.5,
                    self.peak_abs_mag - 5.0, self.peak_abs_mag + 5.0, rng,
                )
            };

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: peak_mag,
                transient_type: TransientType::Tde,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.1, 0.1, 0.0, 1.0, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::Tde
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }

    fn rate_evolution(&self, z: f64) -> f64 {
        if !self.use_rate_evolution {
            1.0
        } else {
            crate::efficiency::tde::galaxy_effects(
                z,
                self.evolution_e_factor,
                self.evolution_density_alpha,
            ) * self.bhmf_model.evolution(z)
                * crate::efficiency::tde::dust_obscuration(z)
        }
    }

    fn unbinned_vt_weight(&self, z: f64, cosmo: &Cosmology) -> Option<f64> {
        if !self.use_rate_evolution {
            return Some(cosmo.comoving_volume(self.z_max) / (1.0 + z.max(0.0)));
        }
        // When use_rate_evolution is active, redshifts are already drawn from
        // p(z) proportional to dV/dz * F(z) * N_BH(z) * O(z) / (1 + z), so each
        // detected event has constant weight equal to the integrated evolved volume.
        let n_steps = 500usize;
        let dz = self.z_max / n_steps as f64;
        let mut integral = 0.0;
        for k in 0..=n_steps {
            let zk = k as f64 * dz;
            let w_trap = if k == 0 || k == n_steps { 0.5 } else { 1.0 };
            let evol = crate::efficiency::tde::galaxy_effects(
                zk,
                self.evolution_e_factor,
                self.evolution_density_alpha,
            ) * self.bhmf_model.evolution(zk)
                * crate::efficiency::tde::dust_obscuration(zk)
                / (1.0 + zk);
            integral += w_trap * self.cosmology.dv_dz(zk) * evol;
        }
        Some(4.0 * std::f64::consts::PI * integral * dz)
    }
}

/// Fast Blue Optical Transient (FBOT) population generator.
///
/// Parameters drawn from Ho et al. (2021, arXiv:2105.08811) Table 10:
/// 38 FBOTs from ZTF Phase I (March 2018 – October 2020).
///
/// Uses the Bazin model: F(t) = A × exp(-(t-t0)/tfall) / (1 + exp(-(t-t0)/trise)), normalized to
/// peak at `peak_abs_mag`, with half-light rise and fade times drawn from the observed sample
/// distributions and converted exactly to the e-folding times `trise`, `tfall`.
pub struct FbotPopulation {
    /// Volumetric rate in Gpc^-3 yr^-1.
    pub rate: f64,
    /// Maximum redshift.
    pub z_max: f64,
    /// Peak absolute magnitude (mean of Gaussian draw).
    pub peak_abs_mag: f64,
    /// MJD range for explosion times.
    pub mjd_min: f64,
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
}

impl FbotPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }
}

impl PopulationGenerator for FbotPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let mut params = HashMap::new();

            // Rest-frame half-light times (Ho+2021 Table 10, g band): rise ~0.5-4.6 d
            // (median ~2.5 d), fade ~1.5-8 d (median ~5.5 d). They are converted exactly to Bazin
            // e-folding times; t0 is left to ParametricModel, which places the explosion where the
            // flux is 1% of peak, and the light curve is normalized to peak at `peak_abs_mag`.
            let t_half_rise = sample_gaussian_clamped(2.5, 1.2, 0.3, 6.0, rng);
            let t_half_fade = sample_gaussian_clamped(5.5, 2.0, 1.0, 15.0, rng);
            let (tau_rise, tau_fall) = bazin_taus_from_half_times(t_half_rise, t_half_fade);
            params.insert("t_half_rise".to_string(), t_half_rise);
            params.insert("t_half_fade".to_string(), t_half_fade);
            params.insert("trise".to_string(), tau_rise);
            params.insert("tfall".to_string(), tau_fall);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag, 1.5,
                    self.peak_abs_mag - 4.0, self.peak_abs_mag + 4.0, rng,
                ),
                transient_type: TransientType::Fbot,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.2, 0.2, 0.0, 1.5, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::Fbot
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// GRB Afterglow population generator.
pub struct AfterglowPopulation {
    pub rate: f64,
    pub z_max: f64,
    pub peak_abs_mag: f64,
    pub mjd_min: f64,
    pub mjd_max: f64,
    pub cosmology: Cosmology,
}

impl AfterglowPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }
}

impl PopulationGenerator for AfterglowPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let e_iso = sample_log_uniform(1e50, 1e54, rng);
            let theta_obs = sample_gaussian_clamped(0.1, 0.1, 0.0, 1.0, rng);
            let n_ism = sample_log_uniform(1e-4, 1.0, rng);

            // Derived broken-power-law shape keys for ParametricModel(Afterglow) without altering RNG draws.
            let theta_c = 0.08_f64;
            let theta_eff = (theta_c * theta_c + theta_obs * theta_obs).sqrt();
            let t_b = (0.5
                * (e_iso / 1e52).powf(1.0 / 3.0)
                * (n_ism / 0.01).powf(-1.0 / 3.0)
                * (theta_eff / 0.1).powf(8.0 / 3.0))
            .clamp(0.55, 30.0);
            let alpha1 = -0.8 - 1.4 * (theta_obs - theta_c).clamp(0.0, 0.8);
            let alpha2 = 1.2 + 0.9 * (theta_obs / 0.4).clamp(0.0, 1.0);

            let mut params = HashMap::new();
            params.insert("E_iso".to_string(), e_iso);
            params.insert("theta_obs".to_string(), theta_obs);
            params.insert("n_ism".to_string(), n_ism);
            params.insert("t_b".to_string(), t_b);
            params.insert("alpha1".to_string(), alpha1);
            params.insert("alpha2".to_string(), alpha2);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag,
                    2.0,
                    self.peak_abs_mag - 5.0,
                    self.peak_abs_mag + 5.0,
                    rng,
                ),
                transient_type: TransientType::Afterglow,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.1, 0.2, 0.0, 2.0, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::Afterglow
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Relativistic shocked cocoon cooling emission from choked/structured relativistic jets.
///
/// Reference: Gottlieb et al. (2018), Piro & Kollmeier (2018).
pub struct ShockedCocoonPopulation {
    /// Volumetric rate in Gpc^-3 yr^-1 (default: ~30.0).
    pub rate: f64,
    /// Maximum redshift (default: 0.30).
    pub z_max: f64,
    /// Peak absolute magnitude (default: -16.0).
    pub peak_abs_mag: f64,
    /// MJD range for explosion times.
    pub mjd_min: f64,
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
}

impl ShockedCocoonPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }
}

impl PopulationGenerator for ShockedCocoonPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let mut params = HashMap::new();
            params.insert("log10_mej".to_string(), sample_log_uniform(1e-3, 0.1, rng).log10());
            params.insert("log10_vej".to_string(), sample_log_uniform(0.10, 0.40, rng).log10());
            params.insert("eta".to_string(), sample_gaussian_clamped(1.5, 0.5, 1.0, 3.0, rng));
            params.insert("log10_tshock".to_string(), sample_gaussian_clamped(2.2, 0.4, 1.5, 3.0, rng));
            params.insert("shocked_fraction".to_string(), sample_gaussian_clamped(0.15, 0.05, 0.05, 0.30, rng));
            params.insert("cos_theta_cocoon".to_string(), sample_gaussian_clamped(0.85, 0.08, 0.70, 0.98, rng));
            params.insert("log10_kappa".to_string(), sample_gaussian_clamped(-0.47, 0.15, -1.0, 0.5, rng));

            // Light-curve timescales for the Bazin shape (ParametricModel's default for this
            // type). No parametric model reads the physical keys above, so derive the photon
            // diffusion time of the cocoon ejecta from them, t_d = sqrt(kappa M / (4 pi c v))
            // (Piro & Kollmeier 2018), and set the half-light times to 0.5 t_d (rise) and t_d
            // (fade): a fast, cooling-envelope-like transient peaking within about a day.
            let t_diff_days = {
                let m_g = 10f64.powf(params["log10_mej"]) * 1.989e33;
                let v_cms = 10f64.powf(params["log10_vej"]) * 2.998e10;
                let kappa = 10f64.powf(params["log10_kappa"]);
                (kappa * m_g / (4.0 * std::f64::consts::PI * 2.998e10 * v_cms)).sqrt() / 86400.0
            }
            .clamp(0.05, 10.0);
            let (tau_rise, tau_fall) = bazin_taus_from_half_times(0.5 * t_diff_days, t_diff_days);
            params.insert("t_half_rise".to_string(), 0.5 * t_diff_days);
            params.insert("t_half_fade".to_string(), t_diff_days);
            params.insert("trise".to_string(), tau_rise);
            params.insert("tfall".to_string(), tau_fall);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag,
                    0.8,
                    self.peak_abs_mag - 2.5,
                    self.peak_abs_mag + 2.5,
                    rng,
                ),
                transient_type: TransientType::ShockedCocoon,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.15, 0.2, 0.0, 2.0, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::ShockedCocoon
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Subluminous Type Iax supernovae (e.g. SN 2002cx, SN 2008ha).
///
/// Deflagrations of white dwarfs with partial burning, producing fast-evolving,
/// subluminous transients with low nickel mass (0.005 - 0.08 M_sun) and low
/// expansion velocities (2000 - 6000 km/s).
///
/// References: Foley et al. (2013), Jha (2017).
pub struct SupernovaIaxPopulation {
    /// Volumetric rate in Gpc^-3 yr^-1 (default: ~3000.0, ~15-30% of normal SNIa rate).
    pub rate: f64,
    /// Maximum redshift (default: 0.20).
    pub z_max: f64,
    /// Peak absolute magnitude (default: -15.0).
    pub peak_abs_mag: f64,
    /// MJD range for explosion times.
    pub mjd_min: f64,
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
}

impl SupernovaIaxPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
        }
    }
}

impl PopulationGenerator for SupernovaIaxPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let mut params = HashMap::new();
            let m_ni = sample_uniform(0.005, 0.08, rng);
            let v_ej = sample_uniform(2000.0, 6000.0, rng);
            let m_ej = sample_uniform(0.10, 0.50, rng);
            let t_rise = sample_uniform(6.0, 14.0, rng);
            let t_fall = sample_uniform(12.0, 25.0, rng);

            params.insert("m_ni".to_string(), m_ni);
            params.insert("v_ej".to_string(), v_ej);
            params.insert("m_ej".to_string(), m_ej);
            params.insert("t_rise".to_string(), t_rise);
            params.insert("t_fall".to_string(), t_fall);

            // Villar shape (ParametricModel's default for this type). The Villar mapping reads
            // tau_rise / tau_fall / gamma, so these used to be ignored apart from beta, and with
            // the default 27 d plateau a beta above 0.037 per day drove the flux through zero.
            let beta = sample_uniform(0.01, 0.04, rng);
            let gamma = sample_uniform(10.0, 25.0, rng);
            insert_villar_from_rise_time(&mut params, t_rise, t_fall, gamma, beta);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag,
                    1.0,
                    -18.0,
                    -13.0,
                    rng,
                ),
                transient_type: TransientType::SupernovaIax,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.15, 0.25, 0.0, 2.5, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::SupernovaIax
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }
}

/// Supernovae interacting with dense circumstellar media (CSM).
///
/// Fast, luminous optical transients powered by shock kinetic energy conversion
/// in dense circumstellar winds or shells (e.g., SNe Ibn, fast Type IIn).
///
/// References: Chevalier & Irwin (2011), Chatzopoulos et al. (2012).
pub struct CsmInteractionPopulation {
    /// Volumetric rate in Gpc^-3 yr^-1 (default: ~250.0).
    pub rate: f64,
    /// Maximum redshift (default: 0.25).
    pub z_max: f64,
    /// Peak absolute magnitude (default: -17.5).
    pub peak_abs_mag: f64,
    /// MJD range for explosion times.
    pub mjd_min: f64,
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
    /// Whether to scale volumetric rate weights by cosmic SFR evolution `R(z)/R(0)`
    /// (Madau & Dickinson 2014, Eq. 15). Defaults to `true`.
    pub use_rate_evolution: bool,
}

impl CsmInteractionPopulation {
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
            use_rate_evolution: true,
        }
    }

    /// Enable or disable Madau & Dickinson (2014) cosmic SFR evolution `R(z)/R(0)`.
    pub fn with_rate_evolution(mut self, enabled: bool) -> Self {
        self.use_rate_evolution = enabled;
        self
    }
}

impl PopulationGenerator for CsmInteractionPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let mut instances = Vec::with_capacity(n);
        for _ in 0..n {
            let z = sample_redshift_volumetric(self.z_max, &self.cosmology, envelope, rng);
            let d_l = self.cosmology.luminosity_distance(z);
            let (ra, dec) = sample_isotropic_sky(rng);
            let t_exp = sample_explosion_time(self.mjd_min, self.mjd_max, rng);

            let mut params = HashMap::new();
            params.insert("log10_mej".to_string(), sample_uniform(-0.3, 0.7, rng));
            params.insert("log10_csm_mass".to_string(), sample_uniform(-1.5, 0.2, rng));
            params.insert("log10_vej".to_string(), sample_uniform(3.7, 4.2, rng));
            params.insert("eta".to_string(), sample_gaussian_clamped(1.5, 0.4, 0.5, 2.5, rng));
            params.insert("log10_rho".to_string(), sample_gaussian_clamped(-13.0, 0.5, -14.5, -11.5, rng));
            params.insert("log10_r0".to_string(), sample_gaussian_clamped(1.0, 0.3, 0.5, 1.8, rng));
            params.insert("log10_kappa".to_string(), sample_gaussian_clamped(-0.47, 0.1, -0.8, -0.2, rng));

            // Villar shape (ParametricModel's default for this type): rise time to peak,
            // exponential decline time, plateau slope and duration. The Villar mapping reads
            // tau_rise / tau_fall / gamma, so these used to be ignored apart from beta, and with
            // the default 27 d plateau a beta above 0.037 per day drove the flux through zero.
            let t_rise = sample_uniform(2.0, 8.0, rng);
            let t_fall = sample_uniform(8.0, 25.0, rng);
            let beta = sample_uniform(0.01, 0.05, rng);
            let gamma = sample_uniform(5.0, 20.0, rng);
            params.insert("t_rise".to_string(), t_rise);
            params.insert("t_fall".to_string(), t_fall);
            insert_villar_from_rise_time(&mut params, t_rise, t_fall, gamma, beta);

            instances.push(TransientInstance {
                coord: SkyCoord::new(ra, dec),
                z,
                d_l,
                t_exp,
                peak_abs_mag: sample_gaussian_clamped(
                    self.peak_abs_mag,
                    0.8,
                    -20.0,
                    -15.0,
                    rng,
                ),
                transient_type: TransientType::CsmInteraction,
                model_params: params,
                mw_extinction_av: mw_extinction_av(ra, dec),
                host_extinction_av: sample_gaussian_clamped(0.15, 0.25, 0.0, 2.5, rng),
            });
        }
        instances
    }

    fn volumetric_rate(&self) -> f64 {
        self.rate
    }

    fn transient_type(&self) -> TransientType {
        TransientType::CsmInteraction
    }

    fn z_max(&self) -> f64 {
        self.z_max
    }

    fn rate_evolution(&self, z: f64) -> f64 {
        if self.use_rate_evolution {
            crate::efficiency::rates::madau_dickinson_sfr_evolution(z)
        } else {
            1.0
        }
    }
}
