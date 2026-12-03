use std::collections::HashMap;

use lightcurve_fitting::SviModelName;

use crate::types::{Band, TransientInstance, TransientType};

use super::cosmology::{extinction_in_band, k_correction_bolometric};
use super::{LightcurveEvaluation, LightcurveModel, Result};

/// Speed of light in cm/s (for wavelength → frequency conversion).
const C_CMS: f64 = 2.998e10;
/// Mpc in cm.
const MPC_CM: f64 = 3.0857e24;

/// Map band short name to effective wavelength in Angstroms.
fn band_wavelength_angstrom(band: &str) -> Option<f64> {
    match band {
        // UV bands (from m4opt instrument configs)
        "FUV" => Some(1600.0),  // UVEX FUV: 160nm
        "NUV" => Some(2600.0),  // ULTRASAT NUV: 260nm (also UVEX NUV at 230nm)
        // Optical/NIR
        "u" => Some(3671.0),
        "g" => Some(4770.0),
        "r" => Some(6231.0),
        "i" => Some(7625.0),
        "z" => Some(8691.0),
        "y" | "Y" => Some(9712.0),
        // LSST names
        "lsstu" => Some(3671.0),
        "lsstg" => Some(4827.0),
        "lsstr" => Some(6223.0),
        "lssti" => Some(7546.0),
        "lsstz" => Some(8691.0),
        "lssty" => Some(9712.0),
        _ => None,
    }
}

/// Fraction of peak flux at explosion when a Bazin instance gives no explicit `t0`.
pub const BAZIN_ONSET_FRACTION: f64 = 0.01;

/// Natural log of the unit-scale Bazin shape g(x) = exp(-x) / (1 + exp(-x / rho)), with
/// x = (t - t0) / tau_fall and rho = tau_rise / tau_fall. Working in ln g keeps every term finite
/// far from the peak, and ln g is concave (minus x minus a softplus), which the solvers rely on.
fn bazin_ln_shape(x: f64, rho: f64) -> f64 {
    let u = -x / rho;
    let softplus = if u > 0.0 { u + (-u).exp().ln_1p() } else { u.exp().ln_1p() };
    -x - softplus
}

/// d/dx of `bazin_ln_shape`: -1 + sigmoid(-x / rho) / rho.
fn bazin_ln_shape_slope(x: f64, rho: f64) -> f64 {
    let u = -x / rho;
    let sigmoid = if u >= 0.0 { 1.0 / (1.0 + (-u).exp()) } else { u.exp() / (1.0 + u.exp()) };
    -1.0 + sigmoid / rho
}

/// Peak position of the unit-scale shape; it has a maximum only for 0 < rho < 1.
fn bazin_shape_peak(rho: f64) -> f64 {
    rho * (1.0 / rho - 1.0).ln()
}

/// Where the unit-scale shape crosses `frac` of its peak, on the rising (`rising = true`) or
/// falling side. Newton's method on h(x) = ln g(x) - ln(frac g_peak), started outside the
/// crossing (h < 0): because h is concave, each tangent step lands between the current point and
/// the root, so the iteration converges monotonically without a bracket. It takes a few to ~15
/// steps, against ~200 for bisection.
fn bazin_shape_crossing(rho: f64, frac: f64, rising: bool) -> f64 {
    let x_pk = bazin_shape_peak(rho);
    let target = bazin_ln_shape(x_pk, rho) + frac.ln();
    let dir = if rising { -1.0 } else { 1.0 };
    let mut step = 1.0;
    while bazin_ln_shape(x_pk + dir * step, rho) > target && step < 1e6 {
        step *= 2.0;
    }
    let mut x = x_pk + dir * step;
    for _ in 0..100 {
        let dx = (bazin_ln_shape(x, rho) - target) / bazin_ln_shape_slope(x, rho);
        x -= dx;
        if !(dx.abs() > 1e-12 * (1.0 + x.abs())) {
            break;
        }
    }
    x
}

/// Fade-to-rise ratio of the half-light times of the unit-scale shape.
fn bazin_half_time_ratio(rho: f64) -> f64 {
    let x_pk = bazin_shape_peak(rho);
    (bazin_shape_crossing(rho, 0.5, false) - x_pk) / (x_pk - bazin_shape_crossing(rho, 0.5, true))
}

/// Bazin e-folding times (tau_rise, tau_fall) whose light curve has the given rest-frame
/// half-light times: `t_half_rise` from half maximum to peak and `t_half_fade` from peak back to
/// half maximum. These are the quantities quoted for fast transients (e.g. Ho et al. 2021,
/// Table 10). Converting with tau = t_half / ln 2 instead makes the curve 2-4x too slow, because
/// the sigmoid rise and the exponential fall overlap around the peak.
///
/// Any ratio t_half_fade / t_half_rise is reachable: the ratio falls monotonically from infinity
/// to 0 as rho = tau_rise / tau_fall goes from 0 to 1. The ratio is solved for in log rho by the
/// Illinois variant of regula falsi (bracketed, superlinear), so a conversion costs a few
/// microseconds; population generators call this once per instance.
pub fn bazin_taus_from_half_times(t_half_rise: f64, t_half_fade: f64) -> (f64, f64) {
    let ln_target = (t_half_fade / t_half_rise).ln();
    let f = |u: f64| bazin_half_time_ratio(u.exp()).ln() - ln_target; // decreasing in u = ln rho
    let (mut a, mut b) = ((1e-6f64).ln(), (1.0f64 - 1e-6).ln());
    let (mut fa, mut fb) = (f(a), f(b));
    let u = if fa <= 0.0 {
        a // ratio beyond the reachable range: the closest end
    } else if fb >= 0.0 {
        b
    } else {
        let mut side = 0;
        let mut c = b;
        for _ in 0..200 {
            c = (a * fb - b * fa) / (fb - fa);
            let fc = f(c);
            if fc == 0.0 || (b - a).abs() < 1e-13 {
                break;
            }
            if fc.signum() == fb.signum() {
                b = c;
                fb = fc;
                if side == -1 {
                    fa *= 0.5;
                }
                side = -1;
            } else {
                a = c;
                fa = fc;
                if side == 1 {
                    fb *= 0.5;
                }
                side = 1;
            }
            if fc.abs() < 1e-13 {
                break;
            }
        }
        c
    };
    let rho = u.exp();
    let fade_unit = bazin_shape_crossing(rho, 0.5, false) - bazin_shape_peak(rho);
    let tau_fall = t_half_fade / fade_unit;
    (rho * tau_fall, tau_fall)
}

/// Sigmoid midpoint t0 (days after explosion) at which the flux at explosion is `frac` of peak.
pub fn bazin_t0_for_onset(tau_rise: f64, tau_fall: f64, frac: f64) -> f64 {
    if !(tau_rise > 0.0 && tau_fall > tau_rise) {
        // no interior maximum: start at the sigmoid midpoint, the pre-fix behaviour for t0 = 0
        return 0.0;
    }
    let rho = tau_rise / tau_fall;
    -bazin_shape_crossing(rho, frac, true) * tau_fall
}

/// Peak of a Bazin light curve over rest-frame days [0, max_phase], from lightcurve-fitting's
/// positional parameters [ln a, b, t0, ln tau_rise, ln tau_fall, ...]. Analytic: for
/// tau_fall > tau_rise the maximum is at t0 + tau_rise ln(tau_fall / tau_rise - 1); otherwise the
/// curve only declines and the visible maximum is at explosion.
pub fn bazin_peak_flux(params: &[f64], max_phase: f64) -> f64 {
    let (a, b, t0) = (params[0].exp(), params[1], params[2]);
    let (tau_rise, tau_fall) = (params[3].exp(), params[4].exp());
    let t_pk = if tau_fall > tau_rise {
        (t0 + tau_rise * (tau_fall / tau_rise - 1.0).ln()).clamp(0.0, max_phase)
    } else {
        0.0
    };
    let dt = t_pk - t0;
    a * (-dt / tau_fall).exp() / (1.0 + (-dt / tau_rise).exp()) + b
}

/// Maps TransientType to the appropriate SviModelName for lightcurve-fitting.
fn default_model_for_type(
    transient_type: crate::types::TransientType,
) -> SviModelName {
    use crate::types::TransientType;
    match transient_type {
        TransientType::Kilonova => SviModelName::MetzgerKN,
        TransientType::SupernovaIa => SviModelName::Bazin,
        TransientType::SupernovaII => SviModelName::Villar,
        TransientType::SupernovaIbc => SviModelName::Villar,
        TransientType::SupernovaIIb => SviModelName::Villar,
        TransientType::SupernovaIax => SviModelName::Villar,
        TransientType::CsmInteraction => SviModelName::Villar,
        TransientType::ShockedCocoon => SviModelName::Bazin,
        TransientType::Tde => SviModelName::Tde,
        TransientType::Fbot => SviModelName::Bazin,
        TransientType::Afterglow => SviModelName::Afterglow,
        TransientType::Custom => SviModelName::Bazin,
    }
}

/// Parametric lightcurve model wrapping lightcurve-fitting's eval_model_flux.
///
/// For MetzgerKN: uses `metzger_kn_mags` which computes per-band apparent AB
/// magnitudes via blackbody emission (temperature from 1-zone ODE).
///
/// For other models: evaluates normalized flux via `eval_model_flux`, then
/// converts to apparent magnitudes using peak_abs_mag + distance modulus.
pub struct ParametricModel {
    /// Override the default model name (otherwise inferred from TransientType).
    pub model_override: Option<SviModelName>,
    /// Per-band color offsets relative to the reference band (magnitudes).
    pub color_offsets: HashMap<String, f64>,
    /// Optional override for maximum rest-frame phase (days) before clamping to 99.0 mag.
    pub max_phase_days: Option<f64>,
}

impl ParametricModel {
    pub fn new() -> Self {
        Self {
            model_override: None,
            color_offsets: HashMap::new(),
            max_phase_days: None,
        }
    }

    pub fn with_model(mut self, model: SviModelName) -> Self {
        self.model_override = Some(model);
        self
    }

    pub fn with_color_offset(mut self, band: &str, offset: f64) -> Self {
        self.color_offsets.insert(band.to_string(), offset);
        self
    }

    pub fn with_max_phase(mut self, max_phase_days: f64) -> Self {
        self.max_phase_days = Some(max_phase_days);
        self
    }

    pub fn default_max_phase_for_model(model: SviModelName) -> f64 {
        match model {
            SviModelName::MetzgerKN => 25.0,
            SviModelName::Tde => 365.0,
            SviModelName::Afterglow => 100.0,
            SviModelName::Bazin | SviModelName::Villar | SviModelName::Arnett => 90.0,
            SviModelName::Magnetar | SviModelName::ShockCooling => 60.0,
        }
    }

    pub fn default_max_phase_for_type(transient_type: TransientType) -> f64 {
        Self::default_max_phase_for_model(default_model_for_type(transient_type))
    }

    pub fn resolved_max_phase(&self, model: SviModelName) -> f64 {
        self.max_phase_days
            .unwrap_or_else(|| Self::default_max_phase_for_model(model))
    }

    pub fn resolved_max_phase_for_type(&self, transient_type: TransientType) -> f64 {
        let model = self
            .model_override
            .unwrap_or_else(|| default_model_for_type(transient_type));
        self.resolved_max_phase(model)
    }
}

impl Default for ParametricModel {
    fn default() -> Self {
        Self::new()
    }
}

impl LightcurveModel for ParametricModel {
    fn evaluate(
        &self,
        instance: &TransientInstance,
        times_mjd: &[f64],
        bands: &[Band],
    ) -> Result<LightcurveEvaluation> {
        let model = self
            .model_override
            .unwrap_or_else(|| default_model_for_type(instance.transient_type));
        let max_phase = self.max_phase_days_for_instance(instance);

        // Convert observer-frame MJD to rest-frame days since explosion.
        let rest_times: Vec<f64> = times_mjd
            .iter()
            .map(|&t| (t - instance.t_exp) / (1.0 + instance.z))
            .collect();

        // Get model parameters as a flat array.
        let params = extract_model_params(instance, model);

        if model == SviModelName::MetzgerKN {
            return self.evaluate_metzger(instance, times_mjd, bands, &rest_times, &params, max_phase);
        }

        // --- Generic path for all other models ---
        let mut norm_flux = lightcurve_fitting::eval_model_flux(model, &params, &rest_times);
        if model == SviModelName::Bazin {
            // A Bazin curve with unit amplitude peaks below 1 (e.g. ~0.5 when tau_fall ~ 2 tau_rise),
            // so normalize by its peak: `peak_abs_mag` is then the actual peak magnitude.
            let peak = bazin_peak_flux(&params, max_phase);
            if peak.is_finite() && peak > 0.0 {
                norm_flux.iter_mut().for_each(|f| *f /= peak);
            }
        }

        let distance_modulus = if instance.d_l > 0.0 {
            let d_l_pc = instance.d_l * 1e6;
            5.0 * (d_l_pc / 10.0).log10()
        } else {
            0.0
        };
        let k_corr = k_correction_bolometric(instance.z);

        let mut seen_bands = std::collections::HashSet::new();
        let unique_bands: Vec<&str> = bands
            .iter()
            .filter_map(|b| if seen_bands.insert(b.0.as_str()) { Some(b.0.as_str()) } else { None })
            .collect();

        let mut apparent_mags = HashMap::with_capacity(unique_bands.len());
        for band_name in unique_bands {
            let mw_ext = extinction_in_band(instance.mw_extinction_av, band_name);
            let host_ext = extinction_in_band(instance.host_extinction_av, band_name);
            let color_offset = self.color_offsets.get(band_name).copied().unwrap_or(0.0);

            let mags: Vec<f64> = norm_flux
                .iter()
                .zip(rest_times.iter())
                .map(|(&f, &t_rest)| {
                    if t_rest < 0.0 || t_rest > max_phase || f <= 0.0 {
                        return 99.0;
                    }
                    let abs_mag = instance.peak_abs_mag - 2.5 * f.log10();
                    abs_mag + distance_modulus + k_corr + mw_ext + host_ext + color_offset
                })
                .collect();

            apparent_mags.insert(band_name.to_string(), mags);
        }

        Ok(LightcurveEvaluation {
            apparent_mags,
            times_mjd: times_mjd.to_vec(),
        })
    }

    fn max_phase_days(&self) -> f64 {
        if let Some(mp) = self.max_phase_days {
            mp
        } else if let Some(model) = self.model_override {
            Self::default_max_phase_for_model(model)
        } else {
            100.0
        }
    }

    fn max_phase_days_for_type(&self, transient_type: TransientType) -> f64 {
        self.resolved_max_phase_for_type(transient_type)
    }
}

impl ParametricModel {
    /// MetzgerKN path: computes per-band apparent AB magnitudes via blackbody.
    fn evaluate_metzger(
        &self,
        instance: &TransientInstance,
        times_mjd: &[f64],
        bands: &[Band],
        rest_times: &[f64],
        params: &[f64],
        max_phase: f64,
    ) -> Result<LightcurveEvaluation> {
        // Build (band_name, frequency_Hz) pairs for unique bands.
        // Frequency in host frame: ν_host = ν_obs * (1 + z)
        let unique_bands: Vec<String> = {
            let mut seen = std::collections::HashSet::new();
            bands.iter().filter_map(|b| {
                if seen.insert(b.0.clone()) { Some(b.0.clone()) } else { None }
            }).collect()
        };

        let band_freqs: Vec<(&str, f64)> = unique_bands
            .iter()
            .filter_map(|name| {
                let lambda_a = band_wavelength_angstrom(name)?;
                // Host-frame frequency: ν = c / λ, with λ in cm (Å * 1e-8)
                let nu_obs = C_CMS / (lambda_a * 1e-8);
                let nu_host = nu_obs * (1.0 + instance.z);
                Some((name.as_str(), nu_host))
            })
            .collect();

        let d_l_cm = instance.d_l * MPC_CM;

        let mag_map = lightcurve_fitting::metzger_kn_mags(params, rest_times, &band_freqs, d_l_cm);

        // Apply extinction to the raw AB mags for unique bands
        let mut apparent_mags = HashMap::with_capacity(unique_bands.len());
        for band_name in &unique_bands {
            if let Some(raw_mags) = mag_map.get(band_name) {
                let mw_ext = extinction_in_band(instance.mw_extinction_av, band_name);
                let host_ext = extinction_in_band(instance.host_extinction_av, band_name);
                let mags: Vec<f64> = raw_mags
                    .iter()
                    .zip(rest_times.iter())
                    .map(|(&m, &t_rest)| {
                        if t_rest < 0.0 || t_rest > max_phase || m >= 90.0 {
                            99.0
                        } else {
                            m + mw_ext + host_ext
                        }
                    })
                    .collect();
                apparent_mags.insert(band_name.clone(), mags);
            } else {
                // Band not recognized — fill with faint
                apparent_mags.insert(band_name.clone(), vec![99.0; times_mjd.len()]);
            }
        }

        Ok(LightcurveEvaluation {
            apparent_mags,
            times_mjd: times_mjd.to_vec(),
        })
    }
}

/// Extract model parameters from the TransientInstance for the given model.
///
/// Maps named parameters to the positional array expected by eval_model_flux.
fn extract_model_params(instance: &TransientInstance, model: SviModelName) -> Vec<f64> {
    let get = |key: &str, default: f64| -> f64 {
        instance.model_params.get(key).copied().unwrap_or(default)
    };

    match model {
        SviModelName::MetzgerKN => {
            // MetzgerKN params: [log10(mej/Msun), log10(vej/c), log10(kappa/(cm^2/g)), t0_offset]
            // Population generators store linear values; convert to log10 here.
            vec![
                get("mej", 0.01).log10(),
                get("vej", 0.2).log10(),
                get("kappa", 1.0).log10(),
                get("t0_offset", 0.0),
            ]
        }
        SviModelName::Bazin => {
            // survey-sim keys (all linear, days in the rest frame):
            //   A        amplitude (irrelevant after peak normalization; default 1)
            //   t0       Bazin sigmoid midpoint, days after explosion (default: the time at which
            //            the rise reaches BAZIN_ONSET_FRACTION of peak, so the light curve starts
            //            faint at explosion instead of at half maximum)
            //   trise    e-folding rise time tau_rise (default 5)
            //   tfall    e-folding fall time tau_fall (default 30)
            //   baseline constant flux offset in units of A (default 0)
            // lightcurve-fitting's positional order is [ln a, b, t0, ln tau_rise, ln tau_fall,
            // sigma_extra] (`bazin_flux_eval`), with a and the timescales in natural log. The
            // baseline is deliberately not read from "c": SupernovaIaPopulation stores its SALT2
            // color under "c", which would otherwise become a permanent flux floor.
            let tau_rise = get("trise", 5.0);
            let tau_fall = get("tfall", 30.0);
            let t0 = instance
                .model_params
                .get("t0")
                .copied()
                .unwrap_or_else(|| bazin_t0_for_onset(tau_rise, tau_fall, BAZIN_ONSET_FRACTION));
            vec![
                get("A", 1.0).ln(),
                get("baseline", 0.0),
                t0,
                tau_rise.ln(),
                tau_fall.ln(),
                0.0, // sigma_extra (noise term, not used in forward evaluation)
            ]
        }
        SviModelName::Villar => {
            // Villar params: [log_A, beta, log_gamma, t0, log_tau_rise, log_tau_fall, log_sigma_extra]
            // All log params are natural log (ln). Population stores log10 values
            // from superphot+ priors (Kenworthy+ 2024, Table 2); convert to ln here.
            let ln10 = std::f64::consts::LN_10;
            vec![
                get("log10_A", 0.096) * ln10,           // log₁₀(A) → ln(A)
                get("beta", 0.008),                       // linear
                get("log10_gamma", 1.43) * ln10,         // log₁₀(γ) → ln(γ)
                get("t0", 0.0),                           // days relative to explosion
                get("log10_tau_rise", 0.67) * ln10,      // log₁₀(τ_rise) → ln(τ_rise)
                get("log10_tau_fall", 1.53) * ln10,      // log₁₀(τ_fall) → ln(τ_fall)
                get("log10_sigma_extra", -1.66) * ln10,  // log₁₀(σ_extra) → ln(σ_extra)
            ]
        }
        SviModelName::Tde => {
            // TDE params: [log_a, b, t0, log_tau_rise, log_tau_fall, alpha, sigma_extra]
            // Sigmoid rise × power-law decay: a * sig(phase/tau_rise) * (1+softplus(phase)/tau_fall)^(-alpha) + b
            // Default log_a=ln(2)≈0.69 so peak flux ≈ 1.0 (sigmoid peaks at 0.5, × exp(ln2) = 1)
            vec![
                get("log_a", 0.69),
                get("b", 0.0),
                get("t0", 0.0),
                get("log_tau_rise", 2.9),   // ln(18) ≈ 18 day rise
                get("log_tau_fall", 4.1),   // ln(60) ≈ 60 day fall
                get("alpha", 1.67),         // 5/3 power-law (TDE fallback)
                0.0,                        // sigma_extra (noise, not used in forward eval)
            ]
        }
        SviModelName::Afterglow => {
            // Afterglow params: [F0, alpha, t0, c]
            vec![
                get("F0", 1.0),
                get("alpha", -1.2),
                get("t0", 0.0),
                get("c", 0.0),
            ]
        }
        SviModelName::Arnett => {
            // Arnett params: [A, t0, tau_m, tau_ni, c]
            vec![
                get("A", 1.0),
                get("t0", 0.0),
                get("tau_m", 15.0),
                get("tau_ni", 8.8),
                get("c", 0.0),
            ]
        }
        SviModelName::Magnetar => {
            // Magnetar params: [A, t0, tau_sd, tau_d, sigma, c]
            vec![
                get("A", 1.0),
                get("t0", 0.0),
                get("tau_sd", 10.0),
                get("tau_d", 5.0),
                get("sigma", 3.0),
                get("c", 0.0),
            ]
        }
        SviModelName::ShockCooling => {
            // ShockCooling params: [A, t0, a, c]
            vec![
                get("A", 1.0),
                get("t0", 0.0),
                get("a", 0.5),
                get("c", 0.0),
            ]
        }
    }
}

#[cfg(test)]
mod bazin_tests {
    //! Regression tests for the Bazin path: survey-sim used to pass linear `[A, t0, tfall, trise, c]`
    //! to lightcurve-fitting's `[ln a, b, t0, ln tau_rise, ln tau_fall, sigma]`, which made Bazin
    //! light curves start up to ~40 mag too bright at explosion and fade at ~1.09 mag/day.
    use super::*;
    use crate::population::generator::{FbotPopulation, ShockedCocoonPopulation, SupernovaIaPopulation};
    use crate::population::PopulationGenerator;
    use crate::types::{SkyCoord, TransientType};
    use rand::SeedableRng;

    const STEP: f64 = 0.01; // rest-frame days

    fn instance(z: f64, tt: TransientType, params: &[(&str, f64)]) -> TransientInstance {
        TransientInstance {
            coord: SkyCoord::new(0.0, 0.0),
            z,
            d_l: crate::types::Cosmology::default().luminosity_distance(z),
            t_exp: 60000.0,
            peak_abs_mag: -19.0,
            transient_type: tt,
            model_params: params.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            mw_extinction_av: 0.0,
            host_extinction_av: 0.0,
        }
    }

    /// Rest-frame r-band light curve on a fine grid from explosion: (times, mags, expected peak).
    fn light_curve(model: &ParametricModel, inst: &TransientInstance) -> (Vec<f64>, Vec<f64>, f64) {
        let max_phase = model.max_phase_days_for_instance(inst);
        let n = (max_phase / STEP) as usize;
        let rest: Vec<f64> = (0..=n).map(|k| k as f64 * STEP).collect();
        let mjd: Vec<f64> = rest.iter().map(|t| inst.t_exp + t * (1.0 + inst.z)).collect();
        let bands: Vec<Band> = mjd.iter().map(|_| Band::new("r")).collect();
        let ev = model.evaluate(inst, &mjd, &bands).expect("evaluate");
        let mu = 5.0 * (inst.d_l * 1e6 / 10.0).log10();
        let expected = inst.peak_abs_mag + mu + k_correction_bolometric(inst.z)
            + extinction_in_band(inst.mw_extinction_av, "r")
            + extinction_in_band(inst.host_extinction_av, "r");
        (rest, ev.apparent_mags["r"].clone(), expected)
    }

    /// Half-light rise and fade times measured from a magnitude light curve (mag + 0.753 = half flux).
    fn half_times(t: &[f64], m: &[f64]) -> (f64, usize, f64, f64) {
        let (k_pk, m_pk) = m.iter().enumerate().fold((0, f64::INFINITY), |a, (k, &x)| if x < a.1 { (k, x) } else { a });
        let half = m_pk + 2.5 * 2f64.log10();
        let k_r = (0..k_pk).rev().find(|&k| m[k] > half).unwrap_or(0);
        let k_f = (k_pk..m.len()).find(|&k| m[k] > half).unwrap_or(m.len() - 1);
        (m_pk, k_pk, t[k_pk] - t[k_r], t[k_f] - t[k_pk])
    }

    /// Cost of the per-instance conversions (run with `--ignored --nocapture`): population
    /// generation calls `bazin_taus_from_half_times` once per instance and every evaluation calls
    /// `bazin_t0_for_onset`, so both must stay at the microsecond level.
    #[test]
    #[ignore]
    fn bazin_conversion_timing() {
        let n = 20_000;
        let t = std::time::Instant::now();
        let mut acc = 0.0;
        for k in 0..n {
            let tr = 0.3 + 5.7 * (k as f64 / n as f64);
            let (a, b) = bazin_taus_from_half_times(tr, 1.0 + 14.0 * ((k * 7919 % n) as f64 / n as f64));
            acc += a + b + bazin_t0_for_onset(a, b, BAZIN_ONSET_FRACTION);
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("taus + t0: {us:.2} us per instance ({acc:.1})");
    }

    #[test]
    fn bazin_params_use_lightcurve_fitting_order_and_units() {
        let inst = instance(0.1, TransientType::Fbot, &[("trise", 2.0), ("tfall", 8.0), ("t0", 6.0), ("A", 3.0)]);
        let p = extract_model_params(&inst, SviModelName::Bazin);
        let want = [3f64.ln(), 0.0, 6.0, 2f64.ln(), 8f64.ln(), 0.0];
        assert_eq!(p.len(), want.len());
        for (a, b) in p.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{p:?} != {want:?}");
        }
        // the SALT2 color stored by SupernovaIaPopulation under "c" must not become a flux floor
        let ia = instance(0.1, TransientType::SupernovaIa, &[("c", 0.25), ("x1", 1.0)]);
        assert_eq!(extract_model_params(&ia, SviModelName::Bazin)[1], 0.0);
    }

    #[test]
    fn half_time_conversion_round_trips() {
        for &(tr, tf) in &[(0.3, 1.0), (1.1, 1.96), (2.5, 5.5), (6.0, 15.0), (4.0, 1.5), (0.1, 0.2), (3.0, 3.0)] {
            let (tau_r, tau_f) = bazin_taus_from_half_times(tr, tf);
            assert!(tau_f > tau_r && tau_r > 0.0, "({tr}, {tf}) -> ({tau_r}, {tau_f})");
            let inst = instance(0.0001, TransientType::Fbot, &[("trise", tau_r), ("tfall", tau_f)]);
            let (t, m, _) = light_curve(&ParametricModel::new().with_max_phase(40.0 * tf.max(tr)), &inst);
            let (_, _, r, f) = half_times(&t, &m);
            assert!((r - tr).abs() < 0.01 * tr + 2.0 * STEP, "rise {r:.3} vs {tr} (taus {tau_r:.3}, {tau_f:.3})");
            assert!((f - tf).abs() < 0.01 * tf + 2.0 * STEP, "fade {f:.3} vs {tf}");
        }
    }

    #[test]
    fn bazin_light_curve_peaks_at_peak_abs_mag_and_starts_faint() {
        let model = ParametricModel::new();
        let (tau_r, tau_f) = bazin_taus_from_half_times(1.1, 2.0); // AT2018cow-like
        for z in [0.01, 0.3, 1.5] {
            let inst = instance(z, TransientType::Fbot, &[("trise", tau_r), ("tfall", tau_f)]);
            let (t, m, expected) = light_curve(&model, &inst);
            let (m_pk, k_pk, r, f) = half_times(&t, &m);
            assert!((m_pk - expected).abs() < 1e-3, "z={z}: peak {m_pk:.3} vs expected {expected:.3}");
            assert!(t[k_pk] > 0.5, "z={z}: peak at {:.2} d after explosion", t[k_pk]);
            // explosion at 1% of peak flux: 5 mag below peak
            assert!((m[0] - m_pk - 5.0).abs() < 0.01, "z={z}: explosion {:.2} mag below peak", m[0] - m_pk);
            assert!((r - 1.1).abs() < 0.03 && (f - 2.0).abs() < 0.03, "z={z}: half-times {r:.2}, {f:.2}");
        }
    }

    #[test]
    fn bazin_populations_peak_at_peak_abs_mag() {
        let pops: Vec<(&str, Box<dyn PopulationGenerator>, ParametricModel)> = vec![
            ("FBOT", Box::new(FbotPopulation::new(1.0, 0.5, -18.7, 60000.0, 60001.0)), ParametricModel::new()),
            ("ShockedCocoon", Box::new(ShockedCocoonPopulation::new(1.0, 0.5, -16.0, 60000.0, 60001.0)),
             ParametricModel::new()),
            ("SNIa (Bazin)", Box::new(SupernovaIaPopulation::new(1.0, 0.5, -19.3, 60000.0, 60001.0)),
             ParametricModel::new().with_model(SviModelName::Bazin)),
        ];
        for (name, pop, model) in pops {
            let mut rng = rand::rngs::SmallRng::seed_from_u64(7);
            for inst in pop.generate(100, &mut rng) {
                let (t, m, expected) = light_curve(&model, &inst);
                let (m_pk, k_pk, r, f) = half_times(&t, &m);
                assert!((m_pk - expected).abs() < 0.01, "{name}: peak {m_pk:.3} vs {expected:.3}");
                assert!(m[0] > m_pk + 4.9, "{name}: only {:.2} mag below peak at explosion", m[0] - m_pk);
                assert!(t[k_pk] > 0.0 && m[m.len() - 1] > m_pk + 0.5, "{name}: no rise and fall");
                if let (Some(tr), Some(tf)) = (inst.model_params.get("t_half_rise"), inst.model_params.get("t_half_fade")) {
                    assert!((r - tr).abs() < 0.02 * tr + 2.0 * STEP, "{name}: rise {r:.3} vs {tr:.3}");
                    assert!((f - tf).abs() < 0.02 * tf + 2.0 * STEP, "{name}: fade {f:.3} vs {tf:.3}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{SkyCoord, TransientType};

    #[test]
    fn test_parametric_max_phase_resolution() {
        let model = ParametricModel::new();

        // Check fallback when no type or override is provided
        assert_eq!(model.max_phase_days(), 100.0);

        // Check type-based resolution
        assert_eq!(model.max_phase_days_for_type(TransientType::Kilonova), 25.0);
        assert_eq!(model.max_phase_days_for_type(TransientType::Tde), 365.0);
        assert_eq!(model.max_phase_days_for_type(TransientType::SupernovaIa), 90.0);
        assert_eq!(model.max_phase_days_for_type(TransientType::SupernovaII), 90.0);
        assert_eq!(model.max_phase_days_for_type(TransientType::Afterglow), 100.0);
        assert_eq!(model.max_phase_days_for_type(TransientType::Fbot), 90.0);

        // Check model override
        let kn_override = ParametricModel::new().with_model(SviModelName::MetzgerKN);
        assert_eq!(kn_override.max_phase_days(), 25.0);
        assert_eq!(kn_override.max_phase_days_for_type(TransientType::Tde), 25.0);

        // Check explicit max_phase_days override
        let explicit = ParametricModel::new().with_max_phase(45.0);
        assert_eq!(explicit.max_phase_days(), 45.0);
        assert_eq!(explicit.max_phase_days_for_type(TransientType::Tde), 45.0);

        // Check instance with and without custom max_phase_days parameter
        let mut inst = TransientInstance {
            coord: SkyCoord { ra: 0.0, dec: 0.0 },
            z: 0.01,
            d_l: 40.0,
            t_exp: 60000.0,
            peak_abs_mag: -16.0,
            transient_type: TransientType::Tde,
            model_params: HashMap::new(),
            mw_extinction_av: 0.0,
            host_extinction_av: 0.0,
        };

        // Without parameter: uses transient_type (TDE -> 365.0)
        assert_eq!(model.max_phase_days_for_instance(&inst), 365.0);

        // With parameter in model_params
        inst.model_params.insert("max_phase_days".to_string(), 123.0);
        assert_eq!(model.max_phase_days_for_instance(&inst), 123.0);
    }
}
