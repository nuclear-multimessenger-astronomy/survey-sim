use rand::Rng;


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

/// Computes `villar_beta_capped` and `villar_tau_rise_for_peak_time` for insert-into-map params.
fn villar_params_from_rise_time(t_rise: f64, t_fall: f64, gamma: f64, beta: f64) -> (f64, f64) {
    let beta = villar_beta_capped(beta, gamma);
    (villar_tau_rise_for_peak_time(t_rise, beta, gamma, t_fall), beta)
}

macro_rules! impl_std_pop_new {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl $ty {
                /// Construct a population generator over redshift `[0, z_max]` and explosion window `[mjd_min, mjd_max]`.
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
        )+
    };
}

macro_rules! pop_meta_methods {
    ($tt:expr) => {
        fn volumetric_rate(&self) -> f64 {
            self.rate
        }

        fn transient_type(&self) -> TransientType {
            $tt
        }

        fn z_max(&self) -> f64 {
            self.z_max
        }
    };
}

/// Sequential scalar RNG draw pass followed by Rayon-parallel cosmology/dust/param construction.
fn generate_two_pass<R: Send>(
    n: usize,
    mut draw: impl FnMut(usize) -> R,
    build: impl Fn(R) -> TransientInstance + Send + Sync,
) -> Vec<TransientInstance> {
    use rayon::prelude::*;
    let raw: Vec<R> = (0..n).map(&mut draw).collect();
    raw.into_par_iter().map(build).collect()
}

/// Draw `(z, d_c, ra_u, sin_dec_u, t_exp_u)` + common isotropic sky/time prefix.
#[inline]
fn draw_base_scalars(
    z_max: f64,
    cosmo: &Cosmology,
    envelope: f64,
    rng: &mut dyn rand::RngCore,
) -> (f64, f64, f64, f64, f64) {
    let (z, d_c) = sample_redshift_volumetric_dc(z_max, cosmo, envelope, rng);
    let ra_u: f64 = rng.random();
    let sin_dec_u: f64 = rng.random();
    let t_exp_u: f64 = rng.random();
    (z, d_c, ra_u, sin_dec_u, t_exp_u)
}

#[inline]
fn build_instance<const K: usize>(
    d_c: f64,
    z: f64,
    ra_u: f64,
    sin_dec_u: f64,
    t_exp_u: f64,
    mjd_min: f64,
    mjd_max: f64,
    peak_abs_mag: f64,
    host_extinction_av: f64,
    transient_type: TransientType,
    pairs: [(&'static str, f64); K],
) -> TransientInstance {
    let ra = ra_u * 360.0;
    let dec = (sin_dec_u * 2.0 - 1.0).asin().to_degrees();
    let model_params = pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    TransientInstance {
        coord: SkyCoord::new(ra, dec),
        z,
        d_l: d_c * (1.0 + z),
        t_exp: mjd_min + t_exp_u * (mjd_max - mjd_min),
        peak_abs_mag,
        transient_type,
        model_params,
        mw_extinction_av: mw_extinction_av(ra, dec),
        host_extinction_av,
    }
}

/// Block-parallel volumetric sampler for uniform-only generators (`host_av_max <= 0`).
/// Preserves the exact sequential `rng` draw stream (`0` skipped draws, `0` over-draws)
/// by drawing only `(2 + extra) * remaining.min(4096)` scalars per block and parallelizing
/// `dv_dz_with_dc`, `asin`, `mw_extinction_av`, and `HashMap` construction across Rayon.
fn generate_volumetric_uniform_parallel(
    n: usize,
    z_max: f64,
    cosmo: &Cosmology,
    envelope: f64,
    extra: usize,
    rng: &mut dyn rand::RngCore,
    build: impl Fn(f64, f64, &[f64]) -> TransientInstance + Send + Sync,
) -> Vec<TransientInstance> {
    use rayon::prelude::*;
    let mut accepted: Vec<(f64, f64, [f64; 4])> = Vec::with_capacity(n);
    let mut leftover: Vec<f64> = Vec::new();

    while accepted.len() < n {
        let remaining = n - accepted.len();
        let block_items = remaining.min(4096);
        let target_len = (2 + extra) * block_items;
        let mut buf = Vec::with_capacity(target_len);
        buf.append(&mut leftover);
        while buf.len() < target_len {
            buf.push(rng.random::<f64>());
        }

        let dv_dc: Vec<(f64, f64)> = buf
            .par_iter()
            .map(|&u| cosmo.dv_dz_with_dc(u * z_max))
            .collect();

        let mut pos = 0usize;
        while accepted.len() < n {
            let mut z_acc = 0.0;
            let mut dc_acc = 0.0;
            let mut did_accept = false;
            while pos + 2 <= buf.len() {
                let z = buf[pos] * z_max;
                let (dvdz, d_c) = dv_dc[pos];
                let accept_u = buf[pos + 1];
                pos += 2;
                if accept_u < dvdz / envelope {
                    z_acc = z;
                    dc_acc = d_c;
                    did_accept = true;
                    break;
                }
            }
            if !did_accept {
                leftover.extend_from_slice(&buf[pos..]);
                break;
            }
            let mut params = [0.0; 4];
            if pos + extra <= buf.len() {
                params[..extra].copy_from_slice(&buf[pos..pos + extra]);
                pos += extra;
                accepted.push((z_acc, dc_acc, params));
            } else {
                let have = buf.len() - pos;
                params[..have].copy_from_slice(&buf[pos..]);
                for k in have..extra {
                    params[k] = rng.random::<f64>();
                }
                accepted.push((z_acc, dc_acc, params));
                break;
            }
        }
    }

    accepted
        .into_par_iter()
        .map(|(z, d_c, params)| build(z, d_c, &params[..extra]))
        .collect()
}

/// Kilonova population generator.
pub struct KilonovaPopulation {
    /// Volumetric rate in `Gpc^-3 yr^-1`.
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Peak absolute magnitude (default: `-16.0`).
    pub peak_abs_mag: f64,
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
    /// Mean of the truncated-Gaussian BNS/sGRB host-galaxy dust prior `A_V` (Fong et al. 2015, 2022; Nugent et al. 2022).
    pub host_av_mean: f64,
    /// Standard deviation of the host-galaxy dust prior `A_V` (mag).
    pub host_av_std: f64,
    /// Upper clamp of the host-galaxy dust prior `A_V` in mag (`<= 0.0` disables host extinction).
    pub host_av_max: f64,
}

impl KilonovaPopulation {
    /// Construct a Metzger-parameterized kilonova population over `[0, z_max]` and `[mjd_min, mjd_max]`.
    pub fn new(rate: f64, z_max: f64, peak_abs_mag: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
            host_av_mean: 0.0,
            host_av_std: 0.0,
            host_av_max: 0.0,
        }
    }

    /// Configure a truncated-Gaussian `[0, max_av]` host-galaxy `A_V` extinction prior (mag).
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
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let mej = sample_log_uniform(0.001, 0.1, rng);
                let vej = sample_gaussian_clamped(0.2, 0.05, 0.05, 0.5, rng);
                let kappa = sample_log_uniform(0.5, 30.0, rng);
                let peak = sample_gaussian_clamped(
                    self.peak_abs_mag, 1.0, self.peak_abs_mag - 3.0, self.peak_abs_mag + 3.0, rng,
                );
                let host_av = if self.host_av_max <= 0.0 {
                    0.0
                } else {
                    sample_gaussian_clamped(self.host_av_mean, self.host_av_std, 0.0, self.host_av_max, rng)
                };
                (z, d_c, ra_u, sin_dec_u, t_exp_u, mej, vej, kappa, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, mej, vej, kappa, peak, host_av)| {
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::Kilonova,
                    [("mej", mej), ("vej", vej), ("kappa", kappa)],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::Kilonova);
}

/// Metzger 1-zone kilonova population with fixed physical parameters.
///
/// Only redshift, sky position, explosion time, and extinction are randomized.
/// The Metzger model computes per-band magnitudes via blackbody emission.
pub struct FixedMetzgerKilonovaPopulation {
    /// Volumetric rate in `Gpc^-3 yr^-1`.
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
    /// Fixed kilonova ejecta mass in solar masses.
    pub mej: f64,
    /// Fixed kilonova ejecta velocity as a fraction of `c`.
    pub vej: f64,
    /// Fixed gray ejecta opacity in `cm^2 / g`.
    pub kappa: f64,
    /// Mean host-galaxy `A_V` extinction (mag).
    pub host_av_mean: f64,
    /// Standard deviation of host-galaxy `A_V` (mag).
    pub host_av_std: f64,
    /// Upper clamp of host-galaxy `A_V` in mag (`<= 0.0` disables host extinction).
    pub host_av_max: f64,
}

impl FixedMetzgerKilonovaPopulation {
    /// Construct a fixed-parameter 1-zone Metzger kilonova population.
    pub fn new(
        rate: f64, z_max: f64, mjd_min: f64, mjd_max: f64,
        mej: f64, vej: f64, kappa: f64,
    ) -> Self {
        Self {
            rate, z_max, mjd_min, mjd_max,
            cosmology: Cosmology::default(),
            mej, vej, kappa,
            host_av_mean: 0.0,
            host_av_std: 0.0,
            host_av_max: 0.0,
        }
    }

    /// Configure a truncated-Gaussian `[0, max_av]` host-galaxy `A_V` extinction prior (mag).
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
        let pairs = [("mej", self.mej), ("vej", self.vej), ("kappa", self.kappa)];
        if self.host_av_max <= 0.0 {
            return generate_volumetric_uniform_parallel(
                n, self.z_max, &self.cosmology, envelope, 3, rng,
                |z, d_c, u| {
                    build_instance(
                        d_c, z, u[0], u[1], u[2], self.mjd_min, self.mjd_max,
                        0.0, 0.0, TransientType::Kilonova, pairs,
                    )
                },
            );
        }
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let host_av = sample_gaussian_clamped(
                    self.host_av_mean, self.host_av_std, 0.0, self.host_av_max, rng,
                );
                (z, d_c, ra_u, sin_dec_u, t_exp_u, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, host_av)| {
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    0.0, host_av, TransientType::Kilonova, pairs,
                )
            },
        )
    }

    pop_meta_methods!(TransientType::Kilonova);
}

/// Bu2026 two-component kilonova population generator (for fiesta surrogate).
pub struct Bu2026KilonovaPopulation {
    /// Volumetric rate in `Gpc^-3 yr^-1`.
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
    /// Mean host-galaxy `A_V` extinction (mag).
    pub host_av_mean: f64,
    /// Standard deviation of host-galaxy `A_V` (mag).
    pub host_av_std: f64,
    /// Upper clamp of host-galaxy `A_V` in mag (`<= 0.0` disables host extinction).
    pub host_av_max: f64,
}

impl Bu2026KilonovaPopulation {
    /// Construct a Bu2026 two-component kilonova population sampling across the surrogate parameter bounds.
    pub fn new(rate: f64, z_max: f64, mjd_min: f64, mjd_max: f64) -> Self {
        Self {
            rate,
            z_max,
            mjd_min,
            mjd_max,
            cosmology: Cosmology::default(),
            host_av_mean: 0.0,
            host_av_std: 0.0,
            host_av_max: 0.0,
        }
    }

    /// Configure a truncated-Gaussian `[0, max_av]` host-galaxy `A_V` extinction prior (mag).
    pub fn with_host_extinction(mut self, mean_av: f64, std_av: f64, max_av: f64) -> Self {
        self.host_av_mean = mean_av;
        self.host_av_std = std_av;
        self.host_av_max = max_av;
        self
    }
}

impl PopulationGenerator for Bu2026KilonovaPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let u = [
                    rng.random::<f64>(), rng.random::<f64>(), rng.random::<f64>(),
                    rng.random::<f64>(), rng.random::<f64>(), rng.random::<f64>(),
                    rng.random::<f64>(),
                ];
                let host_av = if self.host_av_max <= 0.0 {
                    0.0
                } else {
                    sample_gaussian_clamped(
                        self.host_av_mean, self.host_av_std, 0.0, self.host_av_max, rng,
                    )
                };
                (z, d_c, ra_u, sin_dec_u, t_exp_u, u, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, u, host_av)| {
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    0.0, host_av, TransientType::Kilonova,
                    [
                        ("log10_mej_dyn", u[0] * (-1.3 - -4.0) + -4.0),
                        ("v_ej_dyn", u[1] * (0.35 - 0.12) + 0.12),
                        ("Ye_dyn", u[2] * (0.35 - 0.15) + 0.15),
                        ("log10_mej_wind", u[3] * (-0.56 - -4.0) + -4.0),
                        ("v_ej_wind", u[4] * (0.15 - 0.05) + 0.05),
                        ("Ye_wind", u[5] * (0.4 - 0.2) + 0.2),
                        ("inclination_EM", u[6].acos()),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::Kilonova);
}

/// Bu2026 kilonova population with fixed physical parameters.
///
/// Only redshift, sky position, explosion time, and extinction are randomized.
/// If `vary_inclination` is true, inclination is drawn as uniform in cos(iota)
/// instead of using the fixed value.
pub struct FixedBu2026KilonovaPopulation {
    /// Volumetric rate in `Gpc^-3 yr^-1`.
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
    /// `log10` dynamical ejecta mass in solar masses.
    pub log10_mej_dyn: f64,
    /// Dynamical ejecta velocity as a fraction of `c`.
    pub v_ej_dyn: f64,
    /// Dynamical ejecta electron fraction `Y_e`.
    pub ye_dyn: f64,
    /// `log10` post-merger disk-wind ejecta mass in solar masses.
    pub log10_mej_wind: f64,
    /// Disk-wind ejecta velocity as a fraction of `c`.
    pub v_ej_wind: f64,
    /// Disk-wind ejecta electron fraction `Y_e`.
    pub ye_wind: f64,
    /// Viewing inclination angle in radians (`0` = face-on/polar, `π/2` = edge-on/equatorial).
    pub inclination_em: f64,
    /// If true, sample inclination isotropically (`cos ι ~ U(0, 1)`) instead of using `inclination_em`.
    pub vary_inclination: bool,
    /// Mean host-galaxy `A_V` extinction (mag).
    pub host_av_mean: f64,
    /// Standard deviation of host-galaxy `A_V` (mag).
    pub host_av_std: f64,
    /// Upper clamp of host-galaxy `A_V` in mag (`<= 0.0` disables host extinction).
    pub host_av_max: f64,
}

impl FixedBu2026KilonovaPopulation {
    /// Construct a fixed-ejecta Bu2026 two-component kilonova population.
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
            host_av_mean: 0.0,
            host_av_std: 0.0,
            host_av_max: 0.0,
        }
    }

    /// Configure a truncated-Gaussian `[0, max_av]` host-galaxy `A_V` extinction prior (mag).
    pub fn with_host_extinction(mut self, mean_av: f64, std_av: f64, max_av: f64) -> Self {
        self.host_av_mean = mean_av;
        self.host_av_std = std_av;
        self.host_av_max = max_av;
        self
    }
}

impl PopulationGenerator for FixedBu2026KilonovaPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        let build_bu = |z, d_c, ra_u, sin_dec_u, t_exp_u, inc_val, host_av| {
            build_instance(
                d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                0.0, host_av, TransientType::Kilonova,
                [
                    ("log10_mej_dyn", self.log10_mej_dyn),
                    ("v_ej_dyn", self.v_ej_dyn),
                    ("Ye_dyn", self.ye_dyn),
                    ("log10_mej_wind", self.log10_mej_wind),
                    ("v_ej_wind", self.v_ej_wind),
                    ("Ye_wind", self.ye_wind),
                    ("inclination_EM", inc_val),
                ],
            )
        };
        if self.host_av_max <= 0.0 {
            let extra = if self.vary_inclination { 4 } else { 3 };
            return generate_volumetric_uniform_parallel(
                n, self.z_max, &self.cosmology, envelope, extra, rng,
                |z, d_c, u| {
                    let inc_val = if self.vary_inclination { u[3].acos() } else { self.inclination_em };
                    build_bu(z, d_c, u[0], u[1], u[2], inc_val, 0.0)
                },
            );
        }
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let inc_u = if self.vary_inclination { Some(rng.random::<f64>()) } else { None };
                let host_av = sample_gaussian_clamped(
                    self.host_av_mean, self.host_av_std, 0.0, self.host_av_max, rng,
                );
                (z, d_c, ra_u, sin_dec_u, t_exp_u, inc_u, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, inc_u, host_av)| {
                let inc_val = inc_u.map_or(self.inclination_em, f64::acos);
                build_bu(z, d_c, ra_u, sin_dec_u, t_exp_u, inc_val, host_av)
            },
        )
    }

    pop_meta_methods!(TransientType::Kilonova);
}

/// Type Ia Supernova population generator.
pub struct SupernovaIaPopulation {
    /// Volumetric rate in `Gpc^-3 yr^-1`.
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Mean rest-frame B-band peak absolute magnitude (AB).
    pub peak_abs_mag: f64,
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
}

impl_std_pop_new!(
    SupernovaIaPopulation,
    SupernovaIIPopulation,
    SupernovaIbcPopulation,
    SupernovaIIbPopulation,
    FbotPopulation,
    AfterglowPopulation,
    ShockedCocoonPopulation,
    SupernovaIaxPopulation,
);

impl PopulationGenerator for SupernovaIaPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let x1 = sample_gaussian_clamped(0.0, 1.0, -3.0, 3.0, rng);
                let c = sample_gaussian_clamped(0.0, 0.1, -0.3, 0.3, rng);
                let peak = sample_gaussian_clamped(
                    self.peak_abs_mag, 0.15, self.peak_abs_mag - 1.0, self.peak_abs_mag + 1.0, rng,
                );
                let host_av = sample_gaussian_clamped(0.2, 0.3, 0.0, 3.0, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, x1, c, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, x1, c, peak, host_av)| {
                let (trise, tfall, tau_rise, tau_fall, gamma) = salt3_r_shape(x1);
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::SupernovaIa,
                    [
                        ("x1", x1), ("c", c), ("trise", trise), ("tfall", tfall),
                        ("tau_rise", tau_rise), ("tau_fall", tau_fall),
                        ("gamma", gamma), ("beta", 0.0),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::SupernovaIa);
}

/// Type II Supernova population generator.
pub struct SupernovaIIPopulation {
    /// Volumetric rate in `Gpc^-3 yr^-1`.
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Mean peak absolute magnitude (AB).
    pub peak_abs_mag: f64,
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
}

impl PopulationGenerator for SupernovaIIPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let log10_a = sample_gaussian_clamped(0.096, 0.058, -0.3, 0.5, rng);
                let beta = sample_gaussian_clamped(0.008, 0.004, 0.0, 0.03, rng);
                let log10_gamma = sample_gaussian_clamped(1.43, 0.31, 0.0, 2.2, rng);
                let log10_tau_rise = sample_gaussian_clamped(0.67, 0.43, -1.5, 0.95, rng);
                let log10_tau_fall = sample_gaussian_clamped(1.53, 0.30, 0.0, 2.5, rng);
                let log10_sigma_extra = sample_gaussian_clamped(-1.66, 0.34, -3.0, -0.8, rng);
                let peak = sample_gaussian_clamped(
                    self.peak_abs_mag, 0.8, self.peak_abs_mag - 3.0, self.peak_abs_mag + 3.0, rng,
                );
                let host_av = sample_gaussian_clamped(0.3, 0.5, 0.0, 5.0, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, log10_a, beta, log10_gamma, log10_tau_rise, log10_tau_fall, log10_sigma_extra, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, log10_a, beta, log10_gamma, log10_tau_rise, log10_tau_fall, log10_sigma_extra, peak, host_av)| {
                let t0 = villar_t0_for_onset(10f64.powf(log10_tau_rise), VILLAR_ONSET_FRACTION);
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::SupernovaII,
                    [
                        ("log10_A", log10_a), ("beta", beta), ("log10_gamma", log10_gamma),
                        ("t0", t0), ("log10_tau_rise", log10_tau_rise),
                        ("log10_tau_fall", log10_tau_fall), ("log10_sigma_extra", log10_sigma_extra),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::SupernovaII);
}

/// Type Ibc Supernova population generator.
pub struct SupernovaIbcPopulation {
    /// Volumetric rate in `Gpc^-3 yr^-1`.
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Mean peak absolute magnitude (AB).
    pub peak_abs_mag: f64,
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
}

impl PopulationGenerator for SupernovaIbcPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let tpl_u = sample_uniform(0.0, 1.0, rng);
                let peak = sample_gaussian_clamped(
                    self.peak_abs_mag, 0.6, self.peak_abs_mag - 2.0, self.peak_abs_mag + 2.0, rng,
                );
                let host_av = sample_gaussian_clamped(0.2, 0.3, 0.0, 3.0, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, tpl_u, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, tpl_u, peak, host_av)| {
                let row = &IBC_V19_VILLAR[((tpl_u * IBC_V19_VILLAR.len() as f64) as usize)
                    .min(IBC_V19_VILLAR.len() - 1)];
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::SupernovaIbc,
                    [
                        ("beta", row[0]), ("gamma", row[1]), ("t0", row[2]),
                        ("tau_rise", row[3]), ("tau_fall", row[4]),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::SupernovaIbc);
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
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
}

impl PopulationGenerator for SupernovaIIbPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let log10_menv = sample_log_uniform(0.01, 0.30, rng).log10();
                let log10_renv = sample_log_uniform(30.0, 500.0, rng).log10();
                let log10_ee = sample_gaussian_clamped(51.0, 0.2, 50.5, 51.5, rng);
                let peak = sample_gaussian_clamped(
                    self.peak_abs_mag, 0.8, self.peak_abs_mag - 2.5, self.peak_abs_mag + 2.5, rng,
                );
                let host_av = sample_gaussian_clamped(0.2, 0.3, 0.0, 3.0, rng);
                let m_ni_msun = sample_gaussian_clamped(0.09, 0.035, 0.025, 0.22, rng);
                let tau_m_days = sample_gaussian_clamped(14.5, 3.0, 9.0, 22.0, rng);
                let v_phot_1e9 = sample_gaussian_clamped(0.90, 0.20, 0.55, 1.40, rng);
                let t0_gamma_days = sample_gaussian_clamped(35.0, 7.0, 20.0, 55.0, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, log10_menv, log10_renv, log10_ee, peak, host_av, m_ni_msun, tau_m_days, v_phot_1e9, t0_gamma_days)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, log10_menv, log10_renv, log10_ee, peak, host_av, m_ni_msun, tau_m_days, v_phot_1e9, t0_gamma_days)| {
                let t_d = piro2021_diffusion_time_days(10f64.powf(log10_menv), 10f64.powf(log10_ee));
                let (t_half_rise, t_half_fade) = piro2021_r_band_half_times(t_d);
                let (tau_rise, tau_fall) = bazin_taus_from_half_times(t_half_rise, t_half_fade);
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::SupernovaIIb,
                    [
                        ("log10_Menv", log10_menv), ("log10_Renv", log10_renv), ("log10_Ee", log10_ee),
                        ("t_diff", t_d), ("t_half_rise", t_half_rise), ("t_half_fade", t_half_fade),
                        ("trise", tau_rise), ("tfall", tau_fall), ("log10_mni", m_ni_msun.log10()),
                        ("tau_m", tau_m_days), ("v_phot", v_phot_1e9), ("t_0", t0_gamma_days),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::SupernovaIIb);
}

/// TDE population generator.
///
/// When `use_luminosity_function` is true, peak absolute magnitudes are drawn
/// from the Yao et al. (2023) broken power-law luminosity function and the
/// volumetric rate is computed by integrating the LF. This ensures identical
/// population parameters for any survey — only the survey depth determines
/// which TDEs are detected.
pub struct TdePopulation {
    /// Baseline volumetric rate in `Gpc^-3 yr^-1` (integrated automatically when `use_luminosity_function` is true).
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Mean peak absolute magnitude when `use_luminosity_function` is false (AB).
    pub peak_abs_mag: f64,
    /// If true, sample rest-frame g-band luminosity from the Yao+2023 broken power-law LF.
    pub use_luminosity_function: bool,
    /// Yao+2023 broken power-law LF: ϕ(Lg) = N0 / `[(Lg/Lbk)^γ1 + (Lg/Lbk)^γ2]`.
    pub lf_log_lbk: f64,
    /// Faint-end power-law slope `γ1` of the Yao+2023 TDE luminosity function.
    pub lf_gamma1: f64,
    /// Bright-end power-law slope `γ2` of the Yao+2023 TDE luminosity function.
    pub lf_gamma2: f64,
    /// Break normalization `N0` in `Mpc^-3 yr^-1 dex^-1`.
    pub lf_n0: f64,
    /// Brightest sampled absolute g-band magnitude `M_g` bound.
    pub lf_mag_min: f64,
    /// Faintest sampled absolute g-band magnitude `M_g` bound.
    pub lf_mag_max: f64,
    /// Whether to apply Karmen+2026 rate evolution factors: `F(z) × N_BH(z) × O(z)`.
    pub use_rate_evolution: bool,
    /// BHMF model for rate evolution (Illustris or Shankar).
    pub bhmf_model: crate::efficiency::tde::BhmfModel,
    /// Merger enhancement E factor (median of `U[10, 100]` = 30).
    pub evolution_e_factor: f64,
    /// Density evolution slope α (median of `U[1, 2]` = 1.5).
    pub evolution_density_alpha: f64,
    /// Earliest allowed disruption epoch (MJD).
    pub mjd_min: f64,
    /// Latest allowed disruption epoch (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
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
        let (use_evolved, envelope) = if self.use_rate_evolution {
            (
                true,
                distributions::max_dvdz_evolved(
                    self.z_max,
                    &self.cosmology,
                    &self.bhmf_model,
                    self.evolution_e_factor,
                    self.evolution_density_alpha,
                ),
            )
        } else {
            (false, distributions::max_dvdz(self.z_max, &self.cosmology))
        };
        let log_a = 2.0_f64.ln();

        generate_two_pass(
            n,
            |_| {
                let (z, d_c) = if use_evolved {
                    distributions::sample_redshift_evolved_dc(
                        self.z_max,
                        &self.cosmology,
                        &self.bhmf_model,
                        self.evolution_e_factor,
                        self.evolution_density_alpha,
                        envelope,
                        rng,
                    )
                } else {
                    sample_redshift_volumetric_dc(self.z_max, &self.cosmology, envelope, rng)
                };
                let ra_u: f64 = rng.random();
                let sin_dec_u: f64 = rng.random();
                let t_exp_u: f64 = rng.random();
                let m_bh = sample_log_uniform(1e5, 1e8, rng);
                let m_star = sample_gaussian_clamped(1.0, 0.5, 0.1, 10.0, rng);
                let tau_rise = sample_gaussian_clamped(18.0, 10.0, 3.0, 60.0, rng);
                let tau_fall = sample_gaussian_clamped(58.0, 25.0, 10.0, 200.0, rng);
                let alpha = sample_gaussian_clamped(1.67, 0.3, 0.8, 3.0, rng);
                let peak_mag = if self.use_luminosity_function {
                    self.sample_mag_from_lf(rng)
                } else {
                    sample_gaussian_clamped(
                        self.peak_abs_mag, 1.5, self.peak_abs_mag - 5.0, self.peak_abs_mag + 5.0, rng,
                    )
                };
                let host_av = sample_gaussian_clamped(0.1, 0.1, 0.0, 1.0, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, m_bh, m_star, tau_rise, tau_fall, alpha, peak_mag, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, m_bh, m_star, tau_rise, tau_fall, alpha, peak_mag, host_av)| {
                let tde_max_phase = (7.0 * tau_rise + tau_fall * (20.0_f64.powf(1.0 / alpha) - 1.0))
                    .clamp(365.0, 2190.0)
                    .ceil();
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak_mag, host_av, TransientType::Tde,
                    [
                        ("m_bh", m_bh), ("m_star", m_star),
                        ("log_tau_rise", tau_rise.ln()), ("log_tau_fall", tau_fall.ln()),
                        ("alpha", alpha), ("log_a", log_a), ("b", 0.0),
                        ("max_phase_days", tde_max_phase),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::Tde);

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
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
}

impl PopulationGenerator for FbotPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let t_half_rise = sample_gaussian_clamped(2.5, 1.2, 0.3, 6.0, rng);
                let t_half_fade = sample_gaussian_clamped(5.5, 2.0, 1.0, 15.0, rng);
                let peak = sample_gaussian_clamped(
                    self.peak_abs_mag, 1.5, self.peak_abs_mag - 4.0, self.peak_abs_mag + 4.0, rng,
                );
                let host_av = sample_gaussian_clamped(0.2, 0.2, 0.0, 1.5, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, t_half_rise, t_half_fade, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, t_half_rise, t_half_fade, peak, host_av)| {
                let (tau_rise, tau_fall) = bazin_taus_from_half_times(t_half_rise, t_half_fade);
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::Fbot,
                    [
                        ("t_half_rise", t_half_rise), ("t_half_fade", t_half_fade),
                        ("trise", tau_rise), ("tfall", tau_fall),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::Fbot);
}

/// GRB Afterglow population generator.
pub struct AfterglowPopulation {
    /// Volumetric rate in `Gpc^-3 yr^-1`.
    pub rate: f64,
    /// Maximum redshift `z_max`.
    pub z_max: f64,
    /// Mean peak absolute magnitude (AB).
    pub peak_abs_mag: f64,
    /// Earliest allowed burst epoch (MJD).
    pub mjd_min: f64,
    /// Latest allowed burst epoch (MJD).
    pub mjd_max: f64,
    /// Cosmology used for volume sampling and `d_L(z)`.
    pub cosmology: Cosmology,
}

impl PopulationGenerator for AfterglowPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let e_iso = sample_log_uniform(1e50, 1e54, rng);
                let theta_obs = sample_gaussian_clamped(0.1, 0.1, 0.0, 1.0, rng);
                let n_ism = sample_log_uniform(1e-4, 1.0, rng);
                let peak = sample_gaussian_clamped(
                    self.peak_abs_mag, 2.0, self.peak_abs_mag - 5.0, self.peak_abs_mag + 5.0, rng,
                );
                let host_av = sample_gaussian_clamped(0.1, 0.2, 0.0, 2.0, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, e_iso, theta_obs, n_ism, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, e_iso, theta_obs, n_ism, peak, host_av)| {
                let theta_c = 0.08_f64;
                let theta_eff = (theta_c * theta_c + theta_obs * theta_obs).sqrt();
                let t_b = (0.5
                    * (e_iso / 1e52).powf(1.0 / 3.0)
                    * (n_ism / 0.01).powf(-1.0 / 3.0)
                    * (theta_eff / 0.1).powf(8.0 / 3.0))
                .clamp(0.55, 30.0);
                let alpha1 = -0.8 - 1.4 * (theta_obs - theta_c).clamp(0.0, 0.8);
                let alpha2 = 1.2 + 0.9 * (theta_obs / 0.4).clamp(0.0, 1.0);
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::Afterglow,
                    [
                        ("E_iso", e_iso), ("theta_obs", theta_obs), ("n_ism", n_ism),
                        ("t_b", t_b), ("alpha1", alpha1), ("alpha2", alpha2),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::Afterglow);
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
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
}

impl PopulationGenerator for ShockedCocoonPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let log10_mej = sample_log_uniform(1e-3, 0.1, rng).log10();
                let log10_vej = sample_log_uniform(0.10, 0.40, rng).log10();
                let eta = sample_gaussian_clamped(1.5, 0.5, 1.0, 3.0, rng);
                let log10_tshock = sample_gaussian_clamped(2.2, 0.4, 1.5, 3.0, rng);
                let shocked_fraction = sample_gaussian_clamped(0.15, 0.05, 0.05, 0.30, rng);
                let cos_theta_cocoon = sample_gaussian_clamped(0.85, 0.08, 0.70, 0.98, rng);
                let log10_kappa = sample_gaussian_clamped(-0.47, 0.15, -1.0, 0.5, rng);
                let peak = sample_gaussian_clamped(
                    self.peak_abs_mag, 0.8, self.peak_abs_mag - 2.5, self.peak_abs_mag + 2.5, rng,
                );
                let host_av = sample_gaussian_clamped(0.15, 0.2, 0.0, 2.0, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, log10_mej, log10_vej, eta, log10_tshock, shocked_fraction, cos_theta_cocoon, log10_kappa, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, log10_mej, log10_vej, eta, log10_tshock, shocked_fraction, cos_theta_cocoon, log10_kappa, peak, host_av)| {
                let m_g = 10f64.powf(log10_mej) * 1.989e33;
                let v_cms = 10f64.powf(log10_vej) * 2.998e10;
                let kappa = 10f64.powf(log10_kappa);
                let t_diff_days = ((kappa * m_g / (4.0 * std::f64::consts::PI * 2.998e10 * v_cms)).sqrt() / 86400.0)
                    .clamp(0.05, 10.0);
                let (tau_rise, tau_fall) = bazin_taus_from_half_times(0.5 * t_diff_days, t_diff_days);
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::ShockedCocoon,
                    [
                        ("log10_mej", log10_mej), ("log10_vej", log10_vej), ("eta", eta),
                        ("log10_tshock", log10_tshock), ("shocked_fraction", shocked_fraction),
                        ("cos_theta_cocoon", cos_theta_cocoon), ("log10_kappa", log10_kappa),
                        ("t_half_rise", 0.5 * t_diff_days), ("t_half_fade", t_diff_days),
                        ("trise", tau_rise), ("tfall", tau_fall),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::ShockedCocoon);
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
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
}

impl PopulationGenerator for SupernovaIaxPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        let envelope = distributions::max_dvdz(self.z_max, &self.cosmology);
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let m_ni = sample_uniform(0.005, 0.08, rng);
                let v_ej = sample_uniform(2000.0, 6000.0, rng);
                let m_ej = sample_uniform(0.10, 0.50, rng);
                let t_rise = sample_uniform(6.0, 14.0, rng);
                let t_fall = sample_uniform(12.0, 25.0, rng);
                let beta = sample_uniform(0.01, 0.04, rng);
                let gamma = sample_uniform(10.0, 25.0, rng);
                let peak = sample_gaussian_clamped(self.peak_abs_mag, 1.0, -18.0, -13.0, rng);
                let host_av = sample_gaussian_clamped(0.15, 0.25, 0.0, 2.5, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, m_ni, v_ej, m_ej, t_rise, t_fall, beta, gamma, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, m_ni, v_ej, m_ej, t_rise, t_fall, beta, gamma, peak, host_av)| {
                let (tau_rise, beta_cap) = villar_params_from_rise_time(t_rise, t_fall, gamma, beta);
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::SupernovaIax,
                    [
                        ("m_ni", m_ni), ("v_ej", v_ej), ("m_ej", m_ej),
                        ("t_rise", t_rise), ("t_fall", t_fall),
                        ("tau_rise", tau_rise), ("tau_fall", t_fall),
                        ("gamma", gamma), ("beta", beta_cap),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::SupernovaIax);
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
    /// Earliest allowed explosion time (MJD).
    pub mjd_min: f64,
    /// Latest allowed explosion time (MJD).
    pub mjd_max: f64,
    /// Cosmology.
    pub cosmology: Cosmology,
    /// Whether to scale volumetric rate weights by cosmic SFR evolution `R(z)/R(0)`
    /// (Madau & Dickinson 2014, Eq. 15). Defaults to `true`.
    pub use_rate_evolution: bool,
}

impl CsmInteractionPopulation {
    /// Construct a CSM-interaction supernova population over `[0, z_max]` and `[mjd_min, mjd_max]`.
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
        generate_two_pass(
            n,
            |_| {
                let (z, d_c, ra_u, sin_dec_u, t_exp_u) =
                    draw_base_scalars(self.z_max, &self.cosmology, envelope, rng);
                let log10_mej = sample_uniform(-0.3, 0.7, rng);
                let log10_csm_mass = sample_uniform(-1.5, 0.2, rng);
                let log10_vej = sample_uniform(3.7, 4.2, rng);
                let eta = sample_gaussian_clamped(1.5, 0.4, 0.5, 2.5, rng);
                let log10_rho = sample_gaussian_clamped(-13.0, 0.5, -14.5, -11.5, rng);
                let log10_r0 = sample_gaussian_clamped(1.0, 0.3, 0.5, 1.8, rng);
                let log10_kappa = sample_gaussian_clamped(-0.47, 0.1, -0.8, -0.2, rng);
                let t_rise = sample_uniform(2.0, 8.0, rng);
                let t_fall = sample_uniform(8.0, 25.0, rng);
                let beta = sample_uniform(0.01, 0.05, rng);
                let gamma = sample_uniform(5.0, 20.0, rng);
                let peak = sample_gaussian_clamped(self.peak_abs_mag, 0.8, -20.0, -15.0, rng);
                let host_av = sample_gaussian_clamped(0.15, 0.25, 0.0, 2.5, rng);
                (z, d_c, ra_u, sin_dec_u, t_exp_u, log10_mej, log10_csm_mass, log10_vej, eta, log10_rho, log10_r0, log10_kappa, t_rise, t_fall, beta, gamma, peak, host_av)
            },
            |(z, d_c, ra_u, sin_dec_u, t_exp_u, log10_mej, log10_csm_mass, log10_vej, eta, log10_rho, log10_r0, log10_kappa, t_rise, t_fall, beta, gamma, peak, host_av)| {
                let (tau_rise, beta_cap) = villar_params_from_rise_time(t_rise, t_fall, gamma, beta);
                build_instance(
                    d_c, z, ra_u, sin_dec_u, t_exp_u, self.mjd_min, self.mjd_max,
                    peak, host_av, TransientType::CsmInteraction,
                    [
                        ("log10_mej", log10_mej), ("log10_csm_mass", log10_csm_mass),
                        ("log10_vej", log10_vej), ("eta", eta),
                        ("log10_rho", log10_rho), ("log10_r0", log10_r0),
                        ("log10_kappa", log10_kappa), ("t_rise", t_rise),
                        ("t_fall", t_fall), ("tau_rise", tau_rise),
                        ("tau_fall", t_fall), ("gamma", gamma), ("beta", beta_cap),
                    ],
                )
            },
        )
    }

    pop_meta_methods!(TransientType::CsmInteraction);

    fn rate_evolution(&self, z: f64) -> f64 {
        if self.use_rate_evolution {
            crate::efficiency::rates::madau_dickinson_sfr_evolution(z)
        } else {
            1.0
        }
    }
}
