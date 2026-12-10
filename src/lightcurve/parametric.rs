use std::collections::HashMap;

use lightcurve_fitting::SviModelName;

use crate::types::{Band, TransientInstance, TransientType};

use super::cosmology::{extinction_in_band, host_extinction_in_band, k_correction_bolometric};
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

/// Sigmoid value at explosion when a Villar instance gives no explicit `t0` (see `villar_t0_for_onset`).
pub const VILLAR_ONSET_FRACTION: f64 = 0.01;

/// Largest fraction of the flux the Villar plateau may lose before the exponential tail takes
/// over (`beta * gamma`). At `beta * gamma >= 1` the plateau term `1 - beta * phase` reaches zero
/// and the curve goes to zero or negative flux, which is not a light curve.
pub const VILLAR_MAX_PLATEAU_DROP: f64 = 0.9;

/// Unit-amplitude Villar et al. (2019) light curve exactly as lightcurve-fitting evaluates it
/// (`villar_flux_eval`): sigmoid rise times a plateau `1 - beta (t - t0)` that hands over to an
/// exponential decline at `t - t0 = gamma`, joined by a logistic weight of steepness 10 per day.
/// All arguments are linear, in rest-frame days.
pub fn villar_unit_flux(beta: f64, gamma: f64, t0: f64, tau_rise: f64, tau_fall: f64, t: f64) -> f64 {
    let phase = t - t0;
    let sig_rise = 1.0 / (1.0 + (-phase / tau_rise).exp());
    let w = 1.0 / (1.0 + (-10.0 * (phase - gamma)).exp());
    let piece_left = 1.0 - beta * phase;
    let piece_right = (1.0 - beta * gamma) * ((gamma - phase) / tau_fall).exp();
    sig_rise * ((1.0 - w) * piece_left + w * piece_right)
}

/// Caps the plateau slope so the plateau loses at most `VILLAR_MAX_PLATEAU_DROP` of its flux.
pub fn villar_beta_capped(beta: f64, gamma: f64) -> f64 {
    if gamma > 0.0 {
        beta.min(VILLAR_MAX_PLATEAU_DROP / gamma)
    } else {
        beta
    }
}

/// Sigmoid midpoint t0 (days after explosion) at which the Villar rise sigmoid is `frac`, so the
/// light curve starts at about `frac` of its peak instead of at half of it (the old `t0 = 0`).
pub fn villar_t0_for_onset(tau_rise: f64, frac: f64) -> f64 {
    tau_rise * ((1.0 - frac) / frac).ln()
}

/// Helper: refine up to the top 6 local maxima basins on a sorted candidate grid `(ts, fs)`
/// using 48-step golden-section search, preventing unimodal lock-on errors on bimodal plateau+join
/// Villar shapes or narrow Gaussian-cutoff transients.
fn refine_top_basins(
    ts: &[f64],
    fs: &[f64],
    eval_one: impl Fn(f64) -> f64,
) -> (f64, f64) {
    if ts.is_empty() {
        return (0.0, 0.0);
    }
    let mut candidates: Vec<usize> = Vec::new();
    let mut k_global = 0usize;
    let mut f_global = f64::NEG_INFINITY;
    for (k, &v) in fs.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if v > f_global {
            f_global = v;
            k_global = k;
        }
        let left_ok = k == 0 || !fs[k - 1].is_finite() || v >= fs[k - 1];
        let right_ok = k + 1 == fs.len() || !fs[k + 1].is_finite() || v >= fs[k + 1];
        if left_ok && right_ok {
            candidates.push(k);
        }
    }
    if !f_global.is_finite() {
        return (ts[0], f64::NEG_INFINITY);
    }
    if !candidates.contains(&k_global) {
        candidates.push(k_global);
    }
    candidates.sort_by(|&i, &j| fs[j].total_cmp(&fs[i]));
    candidates.truncate(6);

    let g = 0.5 * (5f64.sqrt() - 1.0);
    let mut best_t = ts[k_global];
    let mut best_f = f_global;

    for k in candidates {
        if fs[k] > best_f {
            best_f = fs[k];
            best_t = ts[k];
        }
        let mut a = ts[k.saturating_sub(1)];
        let mut b = ts[(k + 1).min(ts.len() - 1)];
        if (b - a).abs() <= 1e-15 {
            continue;
        }
        let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
        let (mut fc, mut fd) = (eval_one(c), eval_one(d));
        for _ in 0..48 {
            if fc > fd {
                b = d;
                d = c;
                fd = fc;
                c = b - g * (b - a);
                fc = eval_one(c);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + g * (b - a);
                fd = eval_one(d);
            }
        }
        let t_ref = 0.5 * (a + b);
        let f_ref = eval_one(t_ref);
        if f_ref.is_finite() && f_ref > best_f {
            best_f = f_ref;
            best_t = t_ref;
        }
    }
    (best_t, best_f)
}

/// Scale-invariant, overflow-safe unit-amplitude Beuermann et al. (1999) / Granot & Sari (2002)
/// broken-power-law afterglow shape:
/// `r = 0.05 * softplus((t - t0) / (0.05 * t_b)) + 1e-6`, `F = (r^(2*alpha1) + r^(2*alpha2))^(-1/2)`.
///
/// Replaces `lightcurve-fitting`'s unscaled 1-day `ln(1 + exp(t - t0))` softplus, which stretched
/// sub-day break times (`t_b < 0.1 d`) into ~6-day rises, while avoiding `exp(x)` float64 overflow
/// at large `(t - t0) / t_b`.
pub fn afterglow_unit_flux(t0: f64, t_b: f64, alpha1: f64, alpha2: f64, t: f64) -> f64 {
    const S_SM: f64 = 0.05;
    const EPS_R: f64 = 1e-6;
    let tb = t_b.max(1e-12);
    let x = (t - t0) / (S_SM * tb);
    let sp = if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    };
    let r = S_SM * sp + EPS_R;
    let ln_r = r.ln();
    let v1 = 2.0 * alpha1 * ln_r;
    let v2 = 2.0 * alpha2 * ln_r;
    let vmax = v1.max(v2);
    let esum = (v1 - vmax).exp() + (v2 - vmax).exp();
    (-0.5 * vmax).exp() * esum.powf(-0.5)
}

fn safe_softplus_1e6(x: f64) -> f64 {
    let sp = if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    };
    sp + 1e-6
}

fn safe_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn eval_parametric_flux(model: SviModelName, params: &[f64], times: &[f64]) -> Vec<f64> {
    if model == SviModelName::Afterglow && params.len() >= 5 {
        let a = params[0].exp();
        let t0 = params[1];
        let t_b = params[2].exp();
        let alpha1 = params[3];
        let alpha2 = params[4];
        return times
            .iter()
            .map(|&t| a * afterglow_unit_flux(t0, t_b, alpha1, alpha2, t))
            .collect();
    }
    if model == SviModelName::Tde && params.len() >= 6 {
        let a = params[0].exp();
        let b = params[1];
        let t0 = params[2];
        let tau_rise = params[3].exp().max(1e-12);
        let tau_fall = params[4].exp().max(1e-12);
        let alpha = params[5];
        return times
            .iter()
            .map(|&t| {
                let phase = t - t0;
                let sig = safe_sigmoid(phase / tau_rise);
                let phase_soft = safe_softplus_1e6(phase);
                let decay = (1.0 + phase_soft / tau_fall).powf(-alpha);
                a * sig * decay + b
            })
            .collect();
    }
    lightcurve_fitting::eval_model_flux(model, params, times)
}

fn characteristic_knots_and_scales(model: SviModelName, params: &[f64]) -> (f64, Vec<f64>) {
    match model {
        SviModelName::Tde if params.len() >= 5 => {
            (params[2], vec![params[3].exp().max(1e-4), params[4].exp().max(1e-4)])
        }
        SviModelName::Afterglow if params.len() >= 3 => {
            (params[1], vec![params[2].exp().max(1e-4)])
        }
        SviModelName::Arnett if params.len() >= 3 => {
            (params[1], vec![params[2].exp().max(1e-4)])
        }
        SviModelName::Magnetar if params.len() >= 4 => {
            (params[1], vec![params[2].exp().max(1e-4), params[3].exp().max(1e-4)])
        }
        SviModelName::ShockCooling if params.len() >= 4 => {
            (params[1], vec![params[3].exp().max(1e-4)])
        }
        SviModelName::Bazin if params.len() >= 5 => {
            (params[2], vec![params[3].exp().max(1e-4), params[4].exp().max(1e-4)])
        }
        SviModelName::Villar if params.len() >= 6 => (
            params[3],
            vec![
                params[4].exp().max(1e-4),
                params[2].exp().max(1e-4),
                params[5].exp().max(1e-4),
            ],
        ),
        _ => (0.0, vec![1.0]),
    }
}

/// Maximum (t_peak, flux) of a unit-amplitude Villar curve over rest-frame days [0, max_phase].
/// Uses a multi-scale linear + logarithmic + knot-anchored grid (`t0`, `t0 + gamma`, `tau_rise`)
/// followed by multi-basin golden-section refinement so bimodal plateau/join profiles and rapid
/// rises always resolve the true global maximum.
pub fn villar_peak(beta: f64, gamma: f64, t0: f64, tau_rise: f64, tau_fall: f64, max_phase: f64) -> (f64, f64) {
    if !(max_phase > 0.0) {
        return (0.0, villar_unit_flux(beta, gamma, t0, tau_rise, tau_fall, 0.0));
    }
    const N: usize = 256;
    let f = |t: f64| -> f64 {
        let v = villar_unit_flux(beta, gamma, t0, tau_rise, tau_fall, t);
        if v.is_finite() { v } else { f64::NEG_INFINITY }
    };
    let h = max_phase / N as f64;
    let mut ts: Vec<f64> = Vec::with_capacity(N + 180);
    for k in 0..=N {
        ts.push(k as f64 * h);
    }
    let t_min_log = 1e-4_f64.min(max_phase * 1e-4).max(1e-8);
    let ln_lo = t_min_log.ln();
    let ln_hi = max_phase.ln();
    if ln_hi > ln_lo {
        for k in 0..=64 {
            ts.push((ln_lo + (ln_hi - ln_lo) * k as f64 / 64.0).exp());
        }
    }
    let tr = tau_rise.max(1e-4);
    for anchor in [t0, t0 + gamma, 0.0] {
        for mult in [-4.0, -2.0, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 9.0, 14.0] {
            let t = anchor + mult * tr;
            if (0.0..=max_phase).contains(&t) {
                ts.push(t);
            }
        }
    }
    for k in 0..=16 {
        let t = (t0 + gamma * k as f64 / 16.0).clamp(0.0, max_phase);
        ts.push(t);
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    ts.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    let fs: Vec<f64> = ts.iter().map(|&t| f(t)).collect();
    refine_top_basins(&ts, &fs, f)
}

/// Villar rise e-folding time whose light curve, started at `VILLAR_ONSET_FRACTION`
/// (`villar_t0_for_onset`), peaks `t_peak` rest-frame days after explosion. Population
/// generators quote "rise time to peak", which is not the sigmoid's e-folding time: the sigmoid
/// climbs from 1% to its midpoint over 4.6 tau_rise, so reading a 10-day rise time as tau_rise
/// would put the peak some 50 days after explosion. The peak time grows monotonically with
/// tau_rise, so this solves for ln tau_rise by Illinois regula falsi (a dozen peak searches).
pub fn villar_tau_rise_for_peak_time(t_peak: f64, beta: f64, gamma: f64, tau_fall: f64) -> f64 {
    // the peak sits at t_peak at the solution, so a window of a few t_peak brackets it
    let max_phase = 3.0 * t_peak + 10.0;
    let peak_after = |ln_tr: f64| {
        let tr = ln_tr.exp();
        villar_peak(beta, gamma, villar_t0_for_onset(tr, VILLAR_ONSET_FRACTION), tr, tau_fall, max_phase).0 - t_peak
    };
    let (mut a, mut b) = ((1e-3f64).ln(), t_peak.max(1e-3).ln());
    let (mut fa, mut fb) = (peak_after(a), peak_after(b));
    if fa >= 0.0 {
        return a.exp();
    }
    if fb <= 0.0 {
        return b.exp();
    }
    let mut side = 0;
    let mut c = b;
    for _ in 0..100 {
        c = (a * fb - b * fa) / (fb - fa);
        let fc = peak_after(c);
        if fc.abs() < 1e-6 * t_peak || (b - a).abs() < 1e-10 {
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
    }
    c.exp()
}

/// Piro (2021) photon diffusion time (days) through an extended envelope of mass `menv_msun` hit
/// by a shock of energy `ee_erg`, with the constants of fiesta's `ShockCoolingModel` (n = 10,
/// delta = 1.1, kappa = 0.2 cm^2/g): t_d = sqrt(3 kappa K M_e / ((n - 1) v_t c)), with
/// K = (n - 3)(3 - delta) / (4 pi (n - delta)) and
/// v_t = sqrt((n - 5)(5 - delta) / ((n - 3)(3 - delta)) * 2 E_e / M_e).
pub fn piro2021_diffusion_time_days(menv_msun: f64, ee_erg: f64) -> f64 {
    let (n, delta, kappa, c) = (10.0f64, 1.1f64, 0.2f64, 2.998e10f64);
    let m = menv_msun * 1.989e33;
    let k = (n - 3.0) * (3.0 - delta) / (4.0 * std::f64::consts::PI * (n - delta));
    let v_t = ((n - 5.0) * (5.0 - delta) / ((n - 3.0) * (3.0 - delta)) * 2.0 * ee_erg / m).sqrt();
    (3.0 * kappa * k * m / ((n - 1.0) * v_t * c)).sqrt() / 86400.0
}

/// Rest-frame r-band half-light times (rise, fade) in days of Piro (2021) shock-cooling emission
/// with diffusion time `t_d_days`. Power laws fitted to fiesta's analytic `ShockCoolingModel`
/// (LSST r, blackbody photosphere) over 3,000 draws from `SupernovaIIbPopulation`'s prior
/// (M_env 0.01-0.3 Msun, R_env 30-500 Rsun, log E_e 51.0 +/- 0.2): the scatter about each fit is
/// 6% (rise) and 4% (fade), and R_env changes the luminosity but hardly the timescales.
pub fn piro2021_r_band_half_times(t_d_days: f64) -> (f64, f64) {
    (0.901 * t_d_days.powf(0.923), 1.008 * t_d_days.powf(0.917))
}

/// Parse a case-insensitive parametric template name into [`SviModelName`].
pub fn parse_svi_model_name(name: &str) -> Option<SviModelName> {
    match name.trim().to_ascii_lowercase().as_str() {
        "bazin" => Some(SviModelName::Bazin),
        "villar" => Some(SviModelName::Villar),
        "tde" => Some(SviModelName::Tde),
        "arnett" => Some(SviModelName::Arnett),
        "magnetar" => Some(SviModelName::Magnetar),
        "shockcooling" | "shock_cooling" | "shock-cooling" => Some(SviModelName::ShockCooling),
        "afterglow" => Some(SviModelName::Afterglow),
        "metzgerkn" | "metzger" | "metzger_kn" => Some(SviModelName::MetzgerKN),
        _ => None,
    }
}

/// Fraction of peak flux at explosion when a generic parametric template (`Tde`, `Afterglow`,
/// `Arnett`, `Magnetar`, `ShockCooling`) gives no explicit `t0`.
pub const PARAMETRIC_ONSET_FRACTION: f64 = 0.01;

/// Maximum `(t_peak, flux)` of a generic parametric model over rest-frame days `[0, max_phase]`,
/// located on a multi-scale linear + logarithmic + knot-anchored grid and refined across top
/// local-maximum basins by 48 golden-section steps.
pub fn model_peak_flux(model: SviModelName, params: &[f64], max_phase: f64) -> (f64, f64) {
    if !(max_phase > 0.0) {
        let v = eval_parametric_flux(model, params, &[0.0])[0];
        return (0.0, v);
    }
    const N: usize = 256;
    let eval_one = |t: f64| -> f64 {
        let v = eval_parametric_flux(model, params, &[t])[0];
        if v.is_finite() { v } else { f64::NEG_INFINITY }
    };
    let h = max_phase / N as f64;
    let mut ts: Vec<f64> = Vec::with_capacity(N + 256);
    for k in 0..=N {
        ts.push(k as f64 * h);
    }
    let t_min_log = 1e-4_f64.min(max_phase * 1e-4).max(1e-8);
    let ln_lo = t_min_log.ln();
    let ln_hi = max_phase.ln();
    if ln_hi > ln_lo {
        for k in 0..=96 {
            ts.push((ln_lo + (ln_hi - ln_lo) * k as f64 / 96.0).exp());
        }
    }
    let (t0, scales) = characteristic_knots_and_scales(model, params);
    if (0.0..=max_phase).contains(&t0) {
        ts.push(t0);
    }
    for s in scales {
        for k in 0..=40 {
            let mult = -3.0 + 11.0 * (k as f64 / 40.0);
            let t = t0 + mult * s;
            if (0.0..=max_phase).contains(&t) {
                ts.push(t);
            }
        }
        for k in 0..=24 {
            let u = -3.0 + 4.0 * (k as f64 / 24.0);
            let off = s * 10f64.powf(u);
            for t in [t0 + off, (t0 - off).max(0.0)] {
                if (0.0..=max_phase).contains(&t) {
                    ts.push(t);
                }
            }
        }
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    ts.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    let fs = eval_parametric_flux(model, params, &ts);
    refine_top_basins(&ts, &fs, eval_one)
}

/// Shift `t0` (>= 0) so a translation-invariant parametric shape starts at `frac` of its
/// peak at `t = 0`, preventing `t = 0` peak blowup when callers omit `t0`.
fn solve_t0_for_onset(
    model: SviModelName,
    params_zero_t0: &[f64],
    t0_idx: usize,
    max_phase: f64,
    frac: f64,
) -> f64 {
    let mut p = params_zero_t0.to_vec();
    p[t0_idx] = 0.0;
    let eval_phase = |phase: f64| -> f64 {
        let v = eval_parametric_flux(model, &p, &[phase])[0];
        if v.is_finite() { v } else { 0.0 }
    };

    const N: usize = 256;
    let (_, scales) = characteristic_knots_and_scales(model, &p);
    let min_scale = scales.iter().copied().fold(1.0_f64, f64::min).max(1e-5);
    let mut phases: Vec<f64> = Vec::with_capacity(N + 256);
    for k in 0..=N {
        phases.push(-max_phase + (2.0 * max_phase) * k as f64 / N as f64);
    }
    phases.push(0.0);
    for &s in &scales {
        for k in 0..=40 {
            let mult = -6.0 + 14.0 * (k as f64 / 40.0);
            phases.push((mult * s).clamp(-max_phase, max_phase));
        }
        for k in 0..=28 {
            let u = -3.5 + 5.0 * (k as f64 / 28.0);
            let off = s * 10f64.powf(u);
            phases.push(off.clamp(-max_phase, max_phase));
            phases.push((-off).clamp(-max_phase, max_phase));
        }
    }
    phases.sort_by(|a, b| a.total_cmp(b));
    phases.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    let vals = eval_parametric_flux(model, &p, &phases);
    let (p_pk, f_pk) = refine_top_basins(&phases, &vals, |ph| {
        let v = eval_parametric_flux(model, &p, &[ph])[0];
        if v.is_finite() { v } else { f64::NEG_INFINITY }
    });
    if !(f_pk.is_finite() && f_pk > 0.0) {
        return 0.0;
    }
    let target = frac * f_pk;

    // Already faint enough at `t0 = 0` (`phase = 0`), provided the peak itself is at `phase >= 0`.
    if p_pk >= 0.0 && eval_phase(0.0) <= target {
        return 0.0;
    }

    // Bracket a point `left < p_pk` where `f(left) <= target`, scaling initial step to `min_scale`.
    let mut right = p_pk;
    let mut step = (0.1 * min_scale).clamp(1e-5, 1.0);
    let mut left = p_pk - step;
    let max_step = 512.0_f64.max(4.0 * max_phase);
    while eval_phase(left) > target && step < max_step {
        right = left;
        step *= 2.0;
        left = p_pk - step;
    }
    if eval_phase(left) > target {
        return 0.0;
    }

    for _ in 0..64 {
        let mid = 0.5 * (left + right);
        if eval_phase(mid) <= target {
            left = mid;
        } else {
            right = mid;
        }
    }
    (-0.5 * (left + right)).max(0.0)
}

/// Read a strictly positive parameter that may be stored as `log10_<key>`, `log_<key>` (natural log),
/// or linear `<key>`, falling back to `default_linear.ln()`. `log10_` takes precedence if present.
fn ln_param_key(
    params: &HashMap<String, f64>,
    log10_key: &str,
    ln_key: &str,
    lin_key: &str,
    default_linear: f64,
) -> f64 {
    if let Some(&v) = params.get(log10_key) {
        v * std::f64::consts::LN_10
    } else if let Some(&v) = params.get(ln_key) {
        v
    } else if let Some(&v) = params.get(lin_key) {
        v.max(1e-30).ln()
    } else {
        default_linear.max(1e-30).ln()
    }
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
        // the population models the early shock-cooling peak, a single fast peak (see
        // SupernovaIIbPopulation), which is a Bazin shape rather than a plateau
        TransientType::SupernovaIIb => SviModelName::Bazin,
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
    /// Cached analytical Wien-peak absolute AB magnitude lower bounds per MetzgerKN parameters.
    metzger_bound_cache: std::sync::RwLock<HashMap<[u64; 4], f64>>,
}

impl ParametricModel {
    /// Create a default `ParametricModel` selecting the template automatically per `TransientType`.
    pub fn new() -> Self {
        Self {
            model_override: None,
            color_offsets: HashMap::new(),
            max_phase_days: None,
            metzger_bound_cache: std::sync::RwLock::new(HashMap::new()),
        }
    }

    /// Override the automatic `TransientType` template selection with an explicit `SviModelName`.
    pub fn with_model(mut self, model: SviModelName) -> Self {
        self.model_override = Some(model);
        self
    }

    /// Add a constant rest/observer AB magnitude color offset (mag) for a specific band.
    pub fn with_color_offset(mut self, band: &str, offset: f64) -> Self {
        self.color_offsets.insert(band.to_string(), offset);
        self
    }

    /// Override the default rest-frame active phase cutoff in days before returning `99.0` mag.
    pub fn with_max_phase(mut self, max_phase_days: f64) -> Self {
        self.max_phase_days = Some(max_phase_days);
        self
    }

    /// Default active rest-frame phase window (days) for each parametric light-curve shape.
    pub fn default_max_phase_for_model(model: SviModelName) -> f64 {
        match model {
            SviModelName::MetzgerKN => 25.0,
            SviModelName::Tde => 365.0,
            SviModelName::Afterglow => 100.0,
            SviModelName::Bazin | SviModelName::Villar | SviModelName::Arnett => 90.0,
            SviModelName::Magnetar | SviModelName::ShockCooling => 60.0,
        }
    }

    /// Default active rest-frame phase window (days) for the template mapped to `transient_type`.
    pub fn default_max_phase_for_type(transient_type: TransientType) -> f64 {
        Self::default_max_phase_for_model(default_model_for_type(transient_type))
    }

    /// Return the configured `max_phase_days` or fall back to [`Self::default_max_phase_for_model`].
    pub fn resolved_max_phase(&self, model: SviModelName) -> f64 {
        self.max_phase_days
            .unwrap_or_else(|| Self::default_max_phase_for_model(model))
    }

    /// Resolve the active rest-frame phase window (days) for `transient_type`.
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
        if times_mjd.is_empty() {
            return Ok(LightcurveEvaluation {
                apparent_mags: HashMap::new(),
                times_mjd: Vec::new(),
            });
        }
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
        let mut norm_flux = eval_parametric_flux(model, &params, &rest_times);
        if model == SviModelName::Bazin {
            // A Bazin curve with unit amplitude peaks below 1 (e.g. ~0.5 when tau_fall ~ 2 tau_rise),
            // so normalize by its peak: `peak_abs_mag` is then the actual peak magnitude.
            let peak = bazin_peak_flux(&params, max_phase);
            if peak.is_finite() && peak > 0.0 {
                norm_flux.iter_mut().for_each(|f| *f /= peak);
            }
        } else if model == SviModelName::Villar {
            // Same for Villar: its amplitude A is not the peak flux (the sigmoid and the plateau
            // slope both pull the maximum below A), so normalize by the numerical peak.
            let (_, peak) = villar_peak(
                params[1],
                params[2].exp(),
                params[3],
                params[4].exp(),
                params[5].exp(),
                max_phase,
            );
            let peak = peak * params[0].exp();
            if peak.is_finite() && peak > 0.0 {
                norm_flux.iter_mut().for_each(|f| *f /= peak);
            }
        } else if matches!(
            model,
            SviModelName::Tde
                | SviModelName::Afterglow
                | SviModelName::Arnett
                | SviModelName::Magnetar
                | SviModelName::ShockCooling
        ) {
            let (_, peak) = model_peak_flux(model, &params, max_phase);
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
            let host_ext =
                host_extinction_in_band(instance.host_extinction_av, band_name, instance.z);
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

    fn peak_abs_mag_bound(&self, instance: &TransientInstance) -> f64 {
        let model = self
            .model_override
            .unwrap_or_else(|| default_model_for_type(instance.transient_type));
        let k_corr = k_correction_bolometric(instance.z.max(0.0));
        if model == SviModelName::MetzgerKN {
            // MetzgerKN computes physical blackbody luminosity independent of instance.peak_abs_mag;
            // apply Rayleigh-Jeans (-7.5 log10(1 + z)) ceiling for hot early blue kilonova emission.
            -19.0 - 7.5 * (1.0 + instance.z.max(0.0)).log10()
        } else {
            let min_color = self
                .color_offsets
                .values()
                .copied()
                .fold(0.0_f64, f64::min);
            instance.peak_abs_mag + k_corr + min_color - 0.35
        }
    }

    fn strict_abs_mag_lower_bound(&self, instance: &TransientInstance) -> Option<f64> {
        let model = self
            .model_override
            .unwrap_or_else(|| default_model_for_type(instance.transient_type));
        if model == SviModelName::MetzgerKN {
            let params = extract_model_params(instance, model);
            let max_phase = self.max_phase_days_for_instance(instance);
            Some(self.metzger_wien_min_abs_mag(&params, max_phase) + k_correction_bolometric(instance.z.max(0.0)))
        } else {
            Some(self.peak_abs_mag_bound(instance))
        }
    }
}

impl ParametricModel {
    /// Compute (with caching) the analytical all-frequency Wien-peak absolute AB magnitude
    /// lower bound across the 300-shell ODE photosphere evolution for `(mej, vej, kappa)`.
    fn metzger_wien_min_abs_mag(&self, params: &[f64], max_phase: f64) -> f64 {
        const H_PLANCK: f64 = 6.62607015e-27;
        const K_BOLTZMANN: f64 = 1.380649e-16;
        let key = [
            params[0].to_bits(),
            params[1].to_bits(),
            params[2].to_bits(),
            max_phase.to_bits(),
        ];
        if let Ok(cache) = self.metzger_bound_cache.read() {
            if let Some(&cached) = cache.get(&key) {
                return cached;
            }
        }
        let d_10pc_cm = 10.0 * 1e-6 * MPC_CM;
        let mut f_max = 0.0_f64;
        for probe_max in [1.0_f64, max_phase.max(25.0)] {
            let (_, grid_temp, grid_r) = metzger_photosphere_grid(params, probe_max);
            for (&temp, &r_ph) in grid_temp.iter().zip(grid_r.iter()) {
                if temp > 0.0 && r_ph > 0.0 {
                    let f_nu = 1.4214355
                        * 2.0
                        * std::f64::consts::PI
                        * (K_BOLTZMANN * temp).powi(3)
                        / (H_PLANCK * H_PLANCK * C_CMS * C_CMS)
                        * (r_ph / d_10pc_cm).powi(2);
                    if f_nu.is_finite() && f_nu > f_max {
                        f_max = f_nu;
                    }
                }
            }
        }
        let bound = if f_max > 0.0 {
            -2.5 * f_max.log10() - 48.6 - 0.50
        } else {
            99.0
        };
        if let Ok(mut cache) = self.metzger_bound_cache.write() {
            cache.insert(key, bound);
        }
        bound
    }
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

        let mag_map = metzger_kn_mags_multishell(params, rest_times, &band_freqs, d_l_cm);
        let k_corr = k_correction_bolometric(instance.z);

        // Apply cosmological bandwidth compression (1 + z) and extinction to raw AB mags
        let mut apparent_mags = HashMap::with_capacity(unique_bands.len());
        for band_name in &unique_bands {
            if let Some(raw_mags) = mag_map.get(band_name) {
                let mw_ext = extinction_in_band(instance.mw_extinction_av, band_name);
                let host_ext =
                    host_extinction_in_band(instance.host_extinction_av, band_name, instance.z);
                let mags: Vec<f64> = raw_mags
                    .iter()
                    .zip(rest_times.iter())
                    .map(|(&m, &t_rest)| {
                        if t_rest < 0.0 || t_rest > max_phase || m >= 90.0 {
                            99.0
                        } else {
                            m + k_corr + mw_ext + host_ext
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

/// Shared 300-shell, 200-step backward-Euler photosphere grid `(grid_t_day, grid_temp, grid_r)`.
fn metzger_photosphere_grid(
    params: &[f64],
    phase_max: f64,
) -> ([f64; 200], [f64; 200], [f64; 200]) {
    const MSUN_CGS: f64 = 1.98847e33;
    const SECS_PER_DAY: f64 = 86400.0;
    const SIGMA_SB: f64 = 5.670374419e-5;
    const BETA_VEL: f64 = 3.0;
    const T_MIN_DAY: f64 = 0.005;
    const N_GRID: usize = 200;
    const N_SHELLS: usize = 300;
    const N_ACTIVE: usize = N_SHELLS - 1;

    let m_tot_msun = 10f64.powf(params[0]).clamp(1e-7, 10.0);
    let v0 = (10f64.powf(params[1]) * C_CMS).clamp(1e-4 * C_CMS, 0.99 * C_CMS);
    let kappa_r = 10f64.powf(params[2]).max(1e-4);

    let log_t_min = T_MIN_DAY.ln();
    let log_t_max = (phase_max * 1.05).max(T_MIN_DAY * 2.0).ln();
    let mut grid_t_day = [0.0_f64; N_GRID];
    for i in 0..N_GRID {
        grid_t_day[i] =
            (log_t_min + (log_t_max - log_t_min) * i as f64 / (N_GRID - 1) as f64).exp();
    }

    let m_min_msun = (1e-8_f64).min(m_tot_msun * 1e-4);
    let log_m_min = m_min_msun.ln();
    let log_m_max = m_tot_msun.ln();
    let mut m_edges = [0.0_f64; N_SHELLS];
    for j in 0..N_SHELLS {
        m_edges[j] =
            (log_m_min + (log_m_max - log_m_min) * j as f64 / (N_SHELLS - 1) as f64).exp();
    }

    let n_active = N_ACTIVE;
    let mut m_sh = [0.0_f64; N_ACTIVE];
    let mut dm_msun = [0.0_f64; N_ACTIVE];
    let mut vm = [0.0_f64; N_ACTIVE];
    let mut xn0 = [0.0_f64; N_ACTIVE];
    let mut xr = [0.0_f64; N_ACTIVE];

    for j in 0..n_active {
        let mj = m_edges[j];
        m_sh[j] = mj;
        dm_msun[j] = m_edges[j + 1] - mj;
        vm[j] = (v0 * (mj / m_tot_msun).powf(-1.0 / BETA_VEL)).min(C_CMS);
        let xnj = 0.8 * std::f64::consts::FRAC_2_PI * (1e-8 / mj).atan();
        xn0[j] = xnj;
        xr[j] = 1.0 - xnj;
    }

    let mut ene = [0.0_f64; N_ACTIVE];
    let mut tau_shells = [0.0_f64; N_ACTIVE];
    let mut grid_temp = [0.0_f64; N_GRID];
    let mut grid_r = [0.0_f64; N_GRID];

    for i in 0..N_GRID {
        let t_day = grid_t_day[i];
        let t_sec = t_day * SECS_PER_DAY;
        let dt_sec = if i == 0 {
            t_sec
        } else {
            (grid_t_day[i] - grid_t_day[i - 1]) * SECS_PER_DAY
        };

        let eth_factor = 0.34 * t_day.powf(0.74);
        let eth_log = if eth_factor > 1e-10 {
            eth_factor.ln_1p() / eth_factor
        } else {
            1.0
        };
        let eth = 0.36 * ((-0.56 * t_day).exp() + eth_log);

        let u_rp = (t_sec - 1.3) / 0.11;
        let time_term = if u_rp > 0.0 {
            (1.0 / u_rp).atan() / std::f64::consts::PI
        } else {
            0.5 - u_rp.atan() / std::f64::consts::PI
        }
        .max(1e-30);
        // Korobkin et al. (2012) / Metzger (2017, Eq. 14) r-process heating normalization: 4.0e18 erg/s/g.
        let edot_rp = 4.0e18 * eth * time_term.powf(1.3);
        let exp_neutron = (-t_sec / 900.0).exp();

        let mut l_dm_msun = 0.0_f64;
        for j in 0..n_active {
            let xn_t = xn0[j] * exp_neutron;
            let edot = 3.2e14 * xn_t + edot_rp;
            let kappa_j = 0.4 * (xn0[j] - xn_t) + kappa_r * xr[j];

            let mj_g = m_sh[j] * MSUN_CGS;
            let vj = vm[j];
            let tdiff = 0.08 * 3.0 * kappa_j * mj_g / (vj * C_CMS * t_sec * BETA_VEL);
            let tesc = (tdiff + t_sec * vj / C_CMS).max(1e-12);

            let loss_rate = 1.0 / t_sec + 1.0 / tesc;
            let ene_new = ((ene[j] + dt_sec * edot) / (1.0 + dt_sec * loss_rate)).max(0.0);
            ene[j] = ene_new;
            l_dm_msun += (ene_new / tesc) * dm_msun[j];

            let r_j = vj * t_sec;
            tau_shells[j] = mj_g * kappa_j / (4.0 * std::f64::consts::PI * r_j * r_j);
        }

        let l_bol = (l_dm_msun * MSUN_CGS).max(0.0);
        let v_ph = if tau_shells[0] >= 1.0 {
            vm[0]
        } else if tau_shells[n_active - 1] <= 1.0 {
            v0
        } else {
            let mut v_cross = v0;
            for j in 0..(n_active - 1) {
                let tau_lo = tau_shells[j];
                let tau_hi = tau_shells[j + 1];
                if tau_lo <= 1.0 && tau_hi >= 1.0 {
                    let denom = tau_hi.ln() - tau_lo.ln();
                    let w = if denom.abs() > 1e-12 {
                        (-tau_lo.ln() / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    v_cross = (vm[j].ln() + w * (vm[j + 1].ln() - vm[j].ln())).exp();
                    break;
                }
            }
            v_cross
        };
        let r_ph = v_ph * t_sec;
        let t_eff = if l_bol > 0.0 && r_ph > 0.0 {
            let t = (l_bol / (4.0 * std::f64::consts::PI * r_ph * r_ph * SIGMA_SB)).powf(0.25);
            if t.is_finite() { t } else { 0.0 }
        } else {
            0.0
        };
        grid_temp[i] = t_eff;
        grid_r[i] = r_ph;
    }

    (grid_t_day, grid_temp, grid_r)
}

/// Evaluate the velocity-stratified 300-shell Metzger (2017, Living Rev. Relativ. 20, 3) /
/// NMMA `eff_metzger_lc` kilonova model with `E_th(0) = 0`, receding `tau = 1` photosphere,
/// and hemispherical Lambertian blackbody flux `F_nu = pi * B_nu(T_eff) * (R_ph / d_L)^2`.
fn metzger_kn_mags_multishell(
    params: &[f64],
    obs_times: &[f64],
    band_frequencies_hz: &[(&str, f64)],
    d_l_cm: f64,
) -> HashMap<String, Vec<f64>> {
    const H_PLANCK: f64 = 6.62607015e-27;
    const K_BOLTZMANN: f64 = 1.380649e-16;
    const T_MIN_DAY: f64 = 0.005;
    const N_GRID: usize = 200;

    let t0 = params[3];
    let phases: Vec<f64> = obs_times.iter().map(|&t| t - t0).collect();
    let phase_max = phases.iter().copied().fold(T_MIN_DAY, f64::max);

    let faint = 99.0;
    if phase_max <= T_MIN_DAY || d_l_cm <= 0.0 || !d_l_cm.is_finite() {
        let mut out = HashMap::new();
        for &(name, _) in band_frequencies_hz {
            out.insert(name.to_string(), vec![faint; obs_times.len()]);
        }
        return out;
    }

    let (grid_t_day, grid_temp, grid_r) = metzger_photosphere_grid(params, phase_max);

    let dist_sq = d_l_cm * d_l_cm;
    let mut result = HashMap::new();
    for &(band_name, nu) in band_frequencies_hz {
        let mags: Vec<f64> = phases
            .iter()
            .map(|&phase| {
                if phase <= 0.0 {
                    return faint;
                }
                let (temp, r_photo) = if phase <= grid_t_day[0] {
                    (grid_temp[0], grid_r[0] * (phase / grid_t_day[0]))
                } else if phase >= grid_t_day[N_GRID - 1] {
                    (grid_temp[N_GRID - 1], grid_r[N_GRID - 1])
                } else {
                    let idx = grid_t_day
                        .partition_point(|&gt| gt < phase)
                        .min(N_GRID - 1)
                        .max(1);
                    let frac =
                        (phase - grid_t_day[idx - 1]) / (grid_t_day[idx] - grid_t_day[idx - 1]);
                    (
                        grid_temp[idx - 1] + frac * (grid_temp[idx] - grid_temp[idx - 1]),
                        grid_r[idx - 1] + frac * (grid_r[idx] - grid_r[idx - 1]),
                    )
                };
                if temp <= 0.0 || r_photo <= 0.0 {
                    return faint;
                }
                let x = (H_PLANCK * nu / (K_BOLTZMANN * temp)).min(700.0);
                let bb_factor =
                    2.0 * std::f64::consts::PI * H_PLANCK * nu * nu * nu / (C_CMS * C_CMS);
                let f_nu = bb_factor / x.exp_m1() * (r_photo * r_photo / dist_sq);
                if f_nu <= 0.0 || !f_nu.is_finite() {
                    return faint;
                }
                -2.5 * f_nu.log10() - 48.6
            })
            .collect();
        result.insert(band_name.to_string(), mags);
    }
    result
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
            // lightcurve-fitting's positional order is [ln A, beta, ln gamma, t0, ln tau_rise,
            // ln tau_fall, ln sigma_extra] (`villar_flux_eval`). Each survey-sim quantity can be
            // given either as log10 (the superphot+-style keys SupernovaIIPopulation stores) or
            // linear, in rest-frame days:
            //   log10_A / A                    amplitude (irrelevant after peak normalization)
            //   beta                           plateau slope, fraction of A per day (capped at
            //                                  VILLAR_MAX_PLATEAU_DROP / gamma)
            //   log10_gamma / gamma            plateau duration
            //   t0                             sigmoid midpoint, days after explosion (default:
            //                                  villar_t0_for_onset, the sigmoid at 1% at explosion)
            //   log10_tau_rise / tau_rise      sigmoid e-folding time
            //   log10_tau_fall / tau_fall      post-plateau e-folding decline time
            // The log10 key wins when both are present. The defaults (an SN II-like plateau) apply
            // only to quantities an instance gives in neither form.
            let ln10 = std::f64::consts::LN_10;
            let ln_of = |log10_key: &str, lin_key: &str, default_log10: f64| -> f64 {
                match (instance.model_params.get(log10_key), instance.model_params.get(lin_key)) {
                    (Some(&v), _) => v * ln10,
                    (None, Some(&v)) => v.ln(),
                    (None, None) => default_log10 * ln10,
                }
            };
            let ln_gamma = ln_of("log10_gamma", "gamma", 1.43);
            let ln_tau_rise = ln_of("log10_tau_rise", "tau_rise", 0.67);
            let t0 = instance
                .model_params
                .get("t0")
                .copied()
                .unwrap_or_else(|| villar_t0_for_onset(ln_tau_rise.exp(), VILLAR_ONSET_FRACTION));
            vec![
                ln_of("log10_A", "A", 0.096),
                villar_beta_capped(get("beta", 0.008), ln_gamma.exp()),
                ln_gamma,
                t0,
                ln_tau_rise,
                ln_of("log10_tau_fall", "tau_fall", 1.53),
                get("log10_sigma_extra", -1.66) * ln10, // noise term, not used in forward evaluation
            ]
        }
        SviModelName::Tde => {
            // lightcurve-fitting TDE params: [ln a, b, t0, ln tau_rise, ln tau_fall, alpha, sigma_extra]
            let ln_a = ln_param_key(&instance.model_params, "log10_a", "log_a", "A", 2.0);
            let b = instance
                .model_params
                .get("b")
                .or_else(|| instance.model_params.get("baseline"))
                .copied()
                .unwrap_or(0.0);
            let ln_tau_rise = ln_param_key(
                &instance.model_params,
                "log10_tau_rise",
                "log_tau_rise",
                "tau_rise",
                18.0,
            );
            let ln_tau_fall = ln_param_key(
                &instance.model_params,
                "log10_tau_fall",
                "log_tau_fall",
                "tau_fall",
                60.0,
            );
            let alpha = get("alpha", 5.0 / 3.0);
            let mut p = vec![ln_a, b, 0.0, ln_tau_rise, ln_tau_fall, alpha, 0.0];
            p[2] = instance.model_params.get("t0").copied().unwrap_or_else(|| {
                solve_t0_for_onset(SviModelName::Tde, &p, 2, 365.0, PARAMETRIC_ONSET_FRACTION)
            });
            p
        }
        SviModelName::Afterglow => {
            // lightcurve-fitting Afterglow params: [ln a, t0, ln t_b, alpha1, alpha2, sigma_extra]
            let ln_a = if instance.model_params.contains_key("log10_A")
                || instance.model_params.contains_key("log_a")
                || instance.model_params.contains_key("A")
            {
                ln_param_key(&instance.model_params, "log10_A", "log_a", "A", 1.0)
            } else {
                get("F0", 1.0).max(1e-30).ln()
            };
            let ln_t_b = ln_param_key(&instance.model_params, "log10_t_b", "log_t_b", "t_b", 1.0);
            let (alpha1, alpha2) = if instance.model_params.contains_key("alpha1")
                || instance.model_params.contains_key("alpha2")
                || !instance.model_params.contains_key("alpha")
            {
                (get("alpha1", -0.8), get("alpha2", 1.6))
            } else {
                // Legacy single power-law decay caller supplying only "alpha"
                let a = get("alpha", -1.2).abs();
                (a, a)
            };
            let mut p = vec![ln_a, 0.0, ln_t_b, alpha1, alpha2, 0.0];
            p[1] = instance.model_params.get("t0").copied().unwrap_or_else(|| {
                if alpha1 < 0.0 && alpha2 > 0.0 {
                    solve_t0_for_onset(
                        SviModelName::Afterglow,
                        &p,
                        1,
                        100.0,
                        PARAMETRIC_ONSET_FRACTION,
                    )
                } else {
                    0.0
                }
            });
            p
        }
        SviModelName::Arnett => {
            // lightcurve-fitting Arnett params: [ln a, t0, ln tau_m, logit_f, sigma_extra]
            let ln_a = ln_param_key(&instance.model_params, "log10_A", "log_a", "A", 1.0);
            let ln_tau_m = ln_param_key(
                &instance.model_params,
                "log10_tau_m",
                "log_tau_m",
                "tau_m",
                15.0,
            );
            let logit_f = if let Some(&v) = instance.model_params.get("logit_f") {
                v
            } else if let Some(&v) = instance
                .model_params
                .get("f_ni")
                .or_else(|| instance.model_params.get("f"))
            {
                let f = v.clamp(1e-6, 1.0 - 1e-6);
                (f / (1.0 - f)).ln()
            } else {
                1.6
            };
            let mut p = vec![ln_a, 0.0, ln_tau_m, logit_f, 0.0];
            p[1] = instance.model_params.get("t0").copied().unwrap_or_else(|| {
                solve_t0_for_onset(
                    SviModelName::Arnett,
                    &p,
                    1,
                    90.0,
                    PARAMETRIC_ONSET_FRACTION,
                )
            });
            p
        }
        SviModelName::Magnetar => {
            // lightcurve-fitting Magnetar params: [ln a, t0, ln tau_sd, ln tau_diff, sigma_extra]
            let ln_a = ln_param_key(&instance.model_params, "log10_A", "log_a", "A", 1.0);
            let ln_tau_sd = ln_param_key(
                &instance.model_params,
                "log10_tau_sd",
                "log_tau_sd",
                "tau_sd",
                10.0,
            );
            let ln_tau_diff = if instance.model_params.contains_key("log10_tau_diff")
                || instance.model_params.contains_key("log_tau_diff")
                || instance.model_params.contains_key("tau_diff")
            {
                ln_param_key(
                    &instance.model_params,
                    "log10_tau_diff",
                    "log_tau_diff",
                    "tau_diff",
                    5.0,
                )
            } else {
                get("tau_d", 5.0).max(1e-30).ln()
            };
            let mut p = vec![ln_a, 0.0, ln_tau_sd, ln_tau_diff, 0.0];
            p[1] = instance.model_params.get("t0").copied().unwrap_or_else(|| {
                solve_t0_for_onset(
                    SviModelName::Magnetar,
                    &p,
                    1,
                    60.0,
                    PARAMETRIC_ONSET_FRACTION,
                )
            });
            p
        }
        SviModelName::ShockCooling => {
            // lightcurve-fitting ShockCooling params: [ln a, t0, n, ln tau_tr, sigma_extra]
            let ln_a = ln_param_key(&instance.model_params, "log10_A", "log_a", "A", 1.0);
            let n = instance
                .model_params
                .get("n")
                .or_else(|| instance.model_params.get("a"))
                .copied()
                .unwrap_or(0.5);
            let ln_tau_tr = ln_param_key(
                &instance.model_params,
                "log10_tau_tr",
                "log_tau_tr",
                "tau_tr",
                5.0,
            );
            let mut p = vec![ln_a, 0.0, n, ln_tau_tr, 0.0];
            p[1] = instance.model_params.get("t0").copied().unwrap_or_else(|| {
                solve_t0_for_onset(
                    SviModelName::ShockCooling,
                    &p,
                    1,
                    60.0,
                    PARAMETRIC_ONSET_FRACTION,
                )
            });
            p
        }
    }
}

#[cfg(test)]
mod bazin_tests {
    //! Regression tests for the Bazin path: survey-sim used to pass linear `[A, t0, tfall, trise, c]`
    //! to lightcurve-fitting's `[ln a, b, t0, ln tau_rise, ln tau_fall, sigma]`, which made Bazin
    //! light curves start up to ~40 mag too bright at explosion and fade at ~1.09 mag/day.
    use super::*;
    use crate::population::generator::{
        FbotPopulation, ShockedCocoonPopulation, SupernovaIIbPopulation, SupernovaIaPopulation,
    };
    use crate::population::PopulationGenerator;
    use crate::types::{SkyCoord, TransientType};
    use rand::SeedableRng;

    pub(super) const STEP: f64 = 0.01; // rest-frame days

    pub(super) fn instance(z: f64, tt: TransientType, params: &[(&str, f64)]) -> TransientInstance {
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
    pub(super) fn light_curve(model: &ParametricModel, inst: &TransientInstance) -> (Vec<f64>, Vec<f64>, f64) {
        let max_phase = model.max_phase_days_for_instance(inst);
        let n = (max_phase / STEP) as usize;
        let rest: Vec<f64> = (0..=n).map(|k| k as f64 * STEP).collect();
        let mjd: Vec<f64> = rest.iter().map(|t| inst.t_exp + t * (1.0 + inst.z)).collect();
        let bands: Vec<Band> = mjd.iter().map(|_| Band::new("r")).collect();
        let ev = model.evaluate(inst, &mjd, &bands).expect("evaluate");
        let mu = 5.0 * (inst.d_l * 1e6 / 10.0).log10();
        let expected = inst.peak_abs_mag + mu + k_correction_bolometric(inst.z)
            + extinction_in_band(inst.mw_extinction_av, "r")
            + host_extinction_in_band(inst.host_extinction_av, "r", inst.z);
        (rest, ev.apparent_mags["r"].clone(), expected)
    }

    /// Half-light rise and fade times measured from a magnitude light curve (mag + 0.753 = half flux).
    pub(super) fn half_times(t: &[f64], m: &[f64]) -> (f64, usize, f64, f64) {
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
            ("SNIIb", Box::new(SupernovaIIbPopulation::new(1.0, 0.5, -16.5, 60000.0, 60001.0)),
             ParametricModel::new()),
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
mod villar_tests {
    //! Regression tests for the Villar path. The mapping read only the log10 superphot+-style keys
    //! that SupernovaIIPopulation stores, so every other population evaluated with Villar fell back
    //! to the SN II plateau defaults: SN IIb, SN Ibc and SN Ia (under `with_model(Villar)`) stored no
    //! shape keys at all, and SN Iax and CSM stored linear keys that were ignored apart from `beta`,
    //! which then drove `1 - beta * gamma` (default gamma 26.9 d) through zero.
    use super::bazin_tests::{half_times, instance, light_curve, STEP};
    use super::*;
    use crate::population::generator::{
        CsmInteractionPopulation, SupernovaIIPopulation, SupernovaIIbPopulation, SupernovaIaPopulation,
        SupernovaIaxPopulation, SupernovaIbcPopulation,
    };
    use crate::population::PopulationGenerator;
    use crate::types::TransientType;
    use rand::SeedableRng;

    /// The parameter vector the Villar mapping produced before this fix.
    fn old_villar_params(inst: &TransientInstance) -> Vec<f64> {
        let get = |k: &str, d: f64| inst.model_params.get(k).copied().unwrap_or(d);
        let ln10 = std::f64::consts::LN_10;
        vec![
            get("log10_A", 0.096) * ln10,
            get("beta", 0.008),
            get("log10_gamma", 1.43) * ln10,
            get("t0", 0.0),
            get("log10_tau_rise", 0.67) * ln10,
            get("log10_tau_fall", 1.53) * ln10,
            get("log10_sigma_extra", -1.66) * ln10,
        ]
    }

    fn villar_populations() -> Vec<(&'static str, Box<dyn PopulationGenerator>)> {
        vec![
            ("SNII", Box::new(SupernovaIIPopulation::new(1.0, 0.5, -17.0, 60000.0, 60001.0))),
            ("SNIbc", Box::new(SupernovaIbcPopulation::new(1.0, 0.5, -17.5, 60000.0, 60001.0))),
            ("SNIax", Box::new(SupernovaIaxPopulation::new(1.0, 0.5, -15.0, 60000.0, 60001.0))),
            ("CSM", Box::new(CsmInteractionPopulation::new(1.0, 0.5, -17.5, 60000.0, 60001.0))),
            ("SNIa (Villar)", Box::new(SupernovaIaPopulation::new(1.0, 0.5, -19.3, 60000.0, 60001.0))),
        ]
    }

    #[test]
    fn villar_unit_flux_matches_lightcurve_fitting() {
        let cases = [(0.008, 27.0, 3.0, 4.7, 34.0), (0.03, 12.0, -5.0, 1.2, 15.0), (0.0, 0.6, 20.0, 9.0, 300.0)];
        for (beta, gamma, t0, tr, tf) in cases {
            let a = 1.7f64;
            let p = [a.ln(), beta, f64::ln(gamma), t0, f64::ln(tr), f64::ln(tf), 0.0];
            let t: Vec<f64> = (0..400).map(|k| -20.0 + 0.5 * k as f64).collect();
            let want = lightcurve_fitting::eval_model_flux(SviModelName::Villar, &p, &t);
            for (ti, w) in t.iter().zip(want) {
                let got = a * villar_unit_flux(beta, gamma, t0, tr, tf, *ti);
                assert!((got - w).abs() <= 1e-12 * (1.0 + w.abs()), "t={ti}: {got} vs {w}");
            }
        }
    }

    #[test]
    fn villar_params_read_log10_and_linear_keys() {
        // linear keys, no t0: onset default, beta capped at 0.9 / gamma
        let inst = instance(0.1, TransientType::SupernovaIax, &[
            ("A", 2.0), ("beta", 0.06), ("gamma", 20.0), ("tau_rise", 3.0), ("tau_fall", 15.0),
        ]);
        let p = extract_model_params(&inst, SviModelName::Villar);
        let want = [2f64.ln(), 0.9 / 20.0, 20f64.ln(), villar_t0_for_onset(3.0, VILLAR_ONSET_FRACTION),
                    3f64.ln(), 15f64.ln()];
        for (k, (a, b)) in p.iter().zip(want).enumerate() {
            assert!((a - b).abs() < 1e-12, "slot {k}: {p:?} != {want:?}");
        }
        // log10 keys win over linear ones; explicit t0 is honoured
        let inst = instance(0.1, TransientType::SupernovaII, &[
            ("log10_gamma", 1.0), ("gamma", 99.0), ("log10_tau_rise", 0.5), ("tau_rise", 99.0), ("t0", -2.0),
        ]);
        let p = extract_model_params(&inst, SviModelName::Villar);
        let ln10 = std::f64::consts::LN_10;
        assert!((p[2] - ln10).abs() < 1e-12 && (p[4] - 0.5 * ln10).abs() < 1e-12 && p[3] == -2.0, "{p:?}");
        // nothing given: the SN II defaults (with the onset t0)
        let p = extract_model_params(&instance(0.1, TransientType::SupernovaII, &[]), SviModelName::Villar);
        assert!((p[2] - 1.43 * ln10).abs() < 1e-12 && (p[5] - 1.53 * ln10).abs() < 1e-12, "{p:?}");
    }

    #[test]
    fn villar_tau_rise_solver_hits_peak_time() {
        for &(t_peak, beta, gamma, tau_fall) in &[(2.0, 0.05, 5.0, 8.0), (8.0, 0.01, 20.0, 25.0), (14.0, 0.04, 10.0, 12.0),
                                                  (6.0, 0.0, 0.6, 40.0)] {
            let beta = villar_beta_capped(beta, gamma);
            let tr = villar_tau_rise_for_peak_time(t_peak, beta, gamma, tau_fall);
            let t0 = villar_t0_for_onset(tr, VILLAR_ONSET_FRACTION);
            let (t_pk, _) = villar_peak(beta, gamma, t0, tr, tau_fall, 200.0);
            assert!((t_pk - t_peak).abs() < 1e-3 * t_peak, "peak at {t_pk:.4} for {t_peak}");
        }
    }

    /// Every population evaluated with Villar uses its own shape, peaks at `peak_abs_mag`, stays
    /// at positive flux, and starts faint at explosion unless it sets its own `t0`.
    #[test]
    fn villar_populations_use_their_own_shape_and_peak_at_peak_abs_mag() {
        let model = ParametricModel::new().with_model(SviModelName::Villar);
        let defaults = old_villar_params(&instance(0.1, TransientType::SupernovaII, &[]));
        for (name, pop) in villar_populations() {
            let mut rng = rand::rngs::SmallRng::seed_from_u64(11);
            for inst in pop.generate(100, &mut rng) {
                let p = extract_model_params(&inst, SviModelName::Villar);
                let shape_is_default = [2usize, 4, 5].iter().all(|&k| (p[k] - defaults[k]).abs() < 1e-9);
                assert!(!shape_is_default, "{name}: fell back to the default Villar shape {p:?}");
                assert!(p[1] * p[2].exp() <= VILLAR_MAX_PLATEAU_DROP + 1e-12, "{name}: plateau crosses zero {p:?}");
                let (t, m, expected) = light_curve(&model, &inst);
                let (m_pk, k_pk, _, _) = half_times(&t, &m);
                assert!((m_pk - expected).abs() < 0.01, "{name}: peak {m_pk:.3} vs {expected:.3}");
                // (the last grid point can round past max_phase, where evaluate returns the 99 sentinel)
                assert!(m[1..m.len() - 1].iter().all(|&x| x < 99.0), "{name}: flux reaches zero {p:?}");
                if !inst.model_params.contains_key("t0") {
                    assert!(m[0] > m_pk + 4.0, "{name}: only {:.2} mag below peak at explosion", m[0] - m_pk);
                }
                if let Some(&t_rise) = inst.model_params.get("t_rise") {
                    assert!((t[k_pk] - t_rise).abs() < 0.01 * t_rise + 2.0 * STEP,
                            "{name}: peak {:.2} d after explosion, t_rise {t_rise:.2}", t[k_pk]);
                }
            }
        }
    }

    /// SN Ia shapes follow SALT3: the r-band peak comes 15-26 rest-frame days after explosion under
    /// both shapes (21-22 d in the templates; the onset convention brings low-stretch peaks a few
    /// days earlier), and higher stretch fades more slowly.
    #[test]
    fn snia_shapes_follow_salt3_stretch() {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(3);
        let insts = SupernovaIaPopulation::new(1.0, 0.1, -19.3, 60000.0, 60001.0).generate(3000, &mut rng);
        let nearest = |x1: f64| {
            insts.iter()
                .min_by(|a, b| (a.model_params["x1"] - x1).abs().total_cmp(&(b.model_params["x1"] - x1).abs()))
                .unwrap()
        };
        for model in [ParametricModel::new(), ParametricModel::new().with_model(SviModelName::Villar)] {
            let mut fades = vec![];
            for x1 in [-2.0, 0.0, 2.0] {
                let (t, m, _) = light_curve(&model, nearest(x1));
                let (_, k_pk, _, fade) = half_times(&t, &m);
                assert!((15.0..26.0).contains(&t[k_pk]), "x1={x1}: peak {:.1} d after explosion", t[k_pk]);
                fades.push(fade);
            }
            assert!(fades[0] < fades[1] && fades[1] < fades[2], "fade half-times not increasing with x1: {fades:?}");
        }
    }

    /// SN IIb follows Piro (2021) shock cooling: the default model is Bazin and the light curve
    /// reproduces the half-light times derived from the envelope's diffusion time.
    #[test]
    fn snIIb_population_has_shock_cooling_timescales() {
        assert_eq!(default_model_for_type(TransientType::SupernovaIIb), SviModelName::Bazin);
        let model = ParametricModel::new();
        let mut rng = rand::rngs::SmallRng::seed_from_u64(5);
        for inst in SupernovaIIbPopulation::new(1.0, 0.1, -16.5, 60000.0, 60001.0).generate(100, &mut rng) {
            let mp = &inst.model_params;
            let t_d = piro2021_diffusion_time_days(10f64.powf(mp["log10_Menv"]), 10f64.powf(mp["log10_Ee"]));
            let (hr, hf) = piro2021_r_band_half_times(t_d);
            assert!((mp["t_half_rise"] - hr).abs() < 1e-12 && (mp["t_half_fade"] - hf).abs() < 1e-12);
            let (t, m, _) = light_curve(&model, &inst);
            let (_, k_pk, r, f) = half_times(&t, &m);
            assert!((r - hr).abs() < 0.02 * hr + 2.0 * STEP && (f - hf).abs() < 0.02 * hf + 2.0 * STEP,
                    "rise {r:.3}/{hr:.3} fade {f:.3}/{hf:.3}");
            // a single fast peak, not the old 27-day plateau
            assert!(t[k_pk] < 15.0 && f < 5.0, "peak {:.1} d after explosion, fade half-time {f:.2} d", t[k_pk]);
        }
    }

    /// Cost of the new per-instance work (run with `--ignored --nocapture`): Iax and CSM generators
    /// solve for tau_rise once per instance, and every Villar evaluation searches for the peak.
    #[test]
    #[ignore]
    fn villar_timing() {
        let n = 2_000;
        let t = std::time::Instant::now();
        let mut acc = 0.0;
        for k in 0..n {
            let x = k as f64 / n as f64;
            acc += villar_tau_rise_for_peak_time(2.0 + 12.0 * x, 0.01 + 0.03 * x, 5.0 + 20.0 * x, 8.0 + 17.0 * x);
        }
        let solve = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        let t = std::time::Instant::now();
        for k in 0..n {
            let x = k as f64 / n as f64;
            acc += villar_peak(0.008, 27.0, 10.0 * x, 4.7, 34.0, 90.0).1;
        }
        let peak = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("tau_rise solve: {solve:.1} us per instance; peak search: {peak:.2} us per evaluation ({acc:.1})");
    }

    /// Before/after statistics for the PR description (run with `--ignored --nocapture`).
    #[test]
    #[ignore]
    fn villar_before_after_summary() {
        fn stats(v: &mut Vec<f64>) -> String {
            v.sort_by(|a, b| a.total_cmp(b));
            let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
            format!("{:6.2} [{:6.2},{:6.2}]", q(0.5), q(0.05), q(0.95))
        }
        let model_new = ParametricModel::new().with_model(SviModelName::Villar);
        let mut pops = villar_populations();
        pops.insert(2, ("SNIIb", Box::new(SupernovaIIbPopulation::new(1.0, 0.5, -16.5, 60000.0, 60001.0))));
        pops.push(("SNIa (Bazin)", Box::new(SupernovaIaPopulation::new(1.0, 0.5, -19.3, 60000.0, 60001.0))));
        println!("class | t_pk | dpk | fade30 (mag/d max over 30 d after peak) | zero-flux | before -> after");
        for (name, pop) in pops {
            let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
            let insts = pop.generate(400, &mut rng);
            for (label, after) in [("before", false), ("after", true)] {
                let (mut tpk, mut dpk, mut fade, mut half) = (vec![], vec![], vec![], vec![]);
                let mut zero = 0;
                for inst in &insts {
                    let (t, m, expected) = if name == "SNIa (Bazin)" {
                        // before: the same instance without the SALT3 shape keys (generic Bazin defaults)
                        let mut stripped = inst.clone();
                        if !after {
                            for k in ["trise", "tfall"] {
                                stripped.model_params.remove(k);
                            }
                        }
                        light_curve(&ParametricModel::new(), &stripped)
                    } else if after {
                        if name == "SNIIb" { light_curve(&ParametricModel::new(), inst) } else { light_curve(&model_new, inst) }
                    } else {
                        // old: unnormalized Villar with the old parameter vector, rest-frame r grid
                        let p = old_villar_params(inst);
                        let n = (90.0 / STEP) as usize;
                        let t: Vec<f64> = (0..=n).map(|k| k as f64 * STEP).collect();
                        let f = lightcurve_fitting::eval_model_flux(SviModelName::Villar, &p, &t);
                        let m: Vec<f64> = f.iter().map(|&x| if x > 0.0 { inst.peak_abs_mag - 2.5 * x.log10() } else { 99.0 }).collect();
                        (t, m, inst.peak_abs_mag)
                    };
                    let (m_pk, k_pk, _, f) = half_times(&t, &m);
                    // flux crossing zero: a jump to the 99 sentinel from within 10 mag of peak
                    // (an exponential tail underflowing far below peak does not count)
                    if (1..m.len() - 1).any(|k| m[k] >= 99.0 && m[k - 1] < m_pk + 10.0) {
                        zero += 1;
                    }
                    tpk.push(t[k_pk]);
                    dpk.push(m_pk - expected);
                    half.push(f);
                    let k_end = (k_pk + (30.0 / STEP) as usize).min(m.len() - 1);
                    let step = (1.0 / STEP) as usize;
                    let mut worst: f64 = 0.0;
                    for k in k_pk..k_end.saturating_sub(step) {
                        if m[k + step] < 99.0 {
                            worst = worst.max(m[k + step] - m[k]);
                        }
                    }
                    fade.push(worst);
                }
                let frac_fast = fade.iter().filter(|&&x| x > 0.3).count() as f64 / fade.len() as f64;
                println!("{name:13} {label:6} t_pk {} | dpk {} | max fade {} | >0.3 mag/d {:4.0}% | zero {:4.1}% | t_half_fade {}",
                         stats(&mut tpk), stats(&mut dpk), stats(&mut fade), 100.0 * frac_fast,
                         100.0 * zero as f64 / insts.len() as f64, stats(&mut half));
            }
        }
    }
}

#[cfg(test)]
mod other_parametric_tests {
    //! Regression tests for Tde, Afterglow, Arnett, Magnetar, and ShockCooling parameter mapping,
    //! peak normalization, and faint explosion onset.
    use super::*;
    use crate::population::generator::{AfterglowPopulation, TdePopulation};
    use crate::population::PopulationGenerator;
    use crate::types::{Band, SkyCoord, TransientType};
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    fn eval_rest_r(model: &ParametricModel, inst: &TransientInstance, step: f64) -> (Vec<f64>, Vec<f64>) {
        let max_phase = model.max_phase_days_for_instance(inst);
        let n = (max_phase / step).floor() as usize;
        let t_rest: Vec<f64> = (0..=n).map(|k| k as f64 * step).collect();
        let mjd: Vec<f64> = t_rest.iter().map(|&t| inst.t_exp + t * (1.0 + inst.z)).collect();
        let bands = vec![Band::new("r"); mjd.len()];
        let ev = model.evaluate(inst, &mjd, &bands).unwrap();
        (t_rest, ev.apparent_mags["r"].clone())
    }

    fn clean_instance(
        transient_type: TransientType,
        peak_abs_mag: f64,
        params: HashMap<String, f64>,
    ) -> TransientInstance {
        TransientInstance {
            coord: SkyCoord::new(0.0, 0.0),
            z: 0.0,
            d_l: 1e-5, // 10 pc -> distance modulus 0
            t_exp: 60000.0,
            peak_abs_mag,
            transient_type,
            model_params: params,
            mw_extinction_av: 0.0,
            host_extinction_av: 0.0,
        }
    }

    #[test]
    fn tde_normalized_and_faint_at_explosion() {
        let mut rng = SmallRng::seed_from_u64(42);
        let pop = TdePopulation::new(100.0, 0.5, -19.5, 60000.0, 60001.0);
        let model = ParametricModel::new();
        for inst in pop.generate(25, &mut rng) {
            let mut clean = inst.clone();
            clean.z = 0.0;
            clean.d_l = 1e-5;
            clean.mw_extinction_av = 0.0;
            clean.host_extinction_av = 0.0;
            let (t, m) = eval_rest_r(&model, &clean, 0.25);
            let m_pk = m.iter().copied().fold(f64::INFINITY, f64::min);
            assert!((m_pk - clean.peak_abs_mag).abs() < 0.01, "TDE peak {m_pk} vs {}", clean.peak_abs_mag);
            assert!(m[0] - m_pk >= 4.8, "TDE onset delta {} < 4.8 mag (m[0]={}, m_pk={})", m[0] - m_pk, m[0], m_pk);
            assert!(m.iter().all(|&x| x.is_finite() && x < 90.0), "TDE curve dropped to sentinel or NaN over {:?}", t.last());
        }
    }

    #[test]
    fn afterglow_broken_power_law_and_legacy_decay() {
        // Rising + broken power law (default alpha1 < 0 < alpha2)
        let mut p1 = HashMap::new();
        p1.insert("t_b".into(), 2.0);
        p1.insert("alpha1".into(), -0.8);
        p1.insert("alpha2".into(), 1.6);
        let model = ParametricModel::new().with_model(SviModelName::Afterglow);
        let inst1 = clean_instance(TransientType::Afterglow, -23.0, p1);
        let (t1, m1) = eval_rest_r(&model, &inst1, 0.05);
        let (k1, m_pk1) = m1.iter().enumerate().fold((0, f64::INFINITY), |a, (i, &v)| if v < a.1 { (i, v) } else { a });
        assert!((m_pk1 - (-23.0)).abs() < 0.01, "Afterglow peak {m_pk1}");
        assert!(m1[0] - m_pk1 >= 4.8, "Afterglow onset delta {}", m1[0] - m_pk1);
        assert!(t1[k1] > 1.0 && t1[k1] < 20.0, "Afterglow t_pk={}", t1[k1]);
        assert!(m1.iter().all(|&x| x.is_finite() && x < 90.0));

        // Longer break time -> later peak
        let mut p_slow = HashMap::new();
        p_slow.insert("t_b".into(), 10.0);
        p_slow.insert("alpha1".into(), -0.8);
        p_slow.insert("alpha2".into(), 1.6);
        let inst_slow = clean_instance(TransientType::Afterglow, -23.0, p_slow);
        let (t_slow, m_slow) = eval_rest_r(&model, &inst_slow, 0.05);
        let k_slow = m_slow.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert!(t_slow[k_slow] > t1[k1], "Larger t_b should peak later: {} vs {}", t_slow[k_slow], t1[k1]);

        // Legacy monotonic decay caller supplying only "alpha"
        let mut p_leg = HashMap::new();
        p_leg.insert("alpha".into(), -1.2);
        let inst_leg = clean_instance(TransientType::Afterglow, -22.0, p_leg);
        let (_, m_leg) = eval_rest_r(&model, &inst_leg, 0.1);
        let m_pk_leg = m_leg.iter().copied().fold(f64::INFINITY, f64::min);
        assert!((m_pk_leg - (-22.0)).abs() < 0.01);
        assert!(*m_leg.last().unwrap() > m_leg[0], "Legacy decay must fade");
        assert!(m_leg.iter().all(|&x| x.is_finite() && x < 90.0));

        // AfterglowPopulation instances must evaluate cleanly without panic
        let mut rng = SmallRng::seed_from_u64(77);
        let pop = AfterglowPopulation::new(1.0, 2.0, -23.0, 60000.0, 60001.0);
        for inst in pop.generate(20, &mut rng) {
            let mut clean = inst.clone();
            clean.z = 0.0;
            clean.d_l = 1e-5;
            clean.mw_extinction_av = 0.0;
            clean.host_extinction_av = 0.0;
            let (_, m) = eval_rest_r(&model, &clean, 0.1);
            let m_pk = m.iter().copied().fold(f64::INFINITY, f64::min);
            assert!((m_pk - clean.peak_abs_mag).abs() < 0.02);
            assert!(m[0] - m_pk >= 4.8);
            assert!(m.iter().all(|&x| x.is_finite() && x < 90.0));
        }
    }

    #[test]
    fn arnett_magnetar_shockcooling_mappings_and_precedence() {
        // Arnett: tau_m=15 d should peak in ~15-35 d (not ~27 mag faint), and longer tau_m peaks later
        let model_ar = ParametricModel::new().with_model(SviModelName::Arnett);
        let mut p_fast = HashMap::new();
        p_fast.insert("tau_m".into(), 6.0);
        p_fast.insert("f_ni".into(), 0.8);
        let mut p_slow = HashMap::new();
        p_slow.insert("log10_tau_m".into(), 22.0_f64.log10());
        p_slow.insert("tau_m".into(), 2.0); // log10_ wins over linear
        let (tf, mf) = eval_rest_r(&model_ar, &clean_instance(TransientType::SupernovaIa, -19.0, p_fast), 0.1);
        let (ts, ms) = eval_rest_r(&model_ar, &clean_instance(TransientType::SupernovaIa, -19.0, p_slow), 0.1);
        let (kf, m_pkf) = mf.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        let (ks, m_pks) = ms.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        assert!((m_pkf - (-19.0)).abs() < 0.01 && (m_pks - (-19.0)).abs() < 0.01);
        assert!(mf[0] - m_pkf >= 4.8 && ms[0] - m_pks >= 4.8);
        assert!(ts[ks] > tf[kf] + 5.0, "Arnett log10_tau_m precedence failed: {} vs {}", ts[ks], tf[kf]);
        assert!(mf.iter().all(|&x| x.is_finite() && x < 90.0));
        assert!(ms.iter().all(|&x| x.is_finite() && x < 90.0));

        // Magnetar: tau_diff ordering & tau_d fallback
        let model_mg = ParametricModel::new().with_model(SviModelName::Magnetar);
        let mut pm1 = HashMap::new();
        pm1.insert("tau_sd".into(), 6.0);
        pm1.insert("tau_d".into(), 3.0);
        let mut pm2 = HashMap::new();
        pm2.insert("tau_sd".into(), 20.0);
        pm2.insert("tau_diff".into(), 12.0);
        let (tm1, mm1) = eval_rest_r(&model_mg, &clean_instance(TransientType::Custom, -20.0, pm1), 0.1);
        let (tm2, mm2) = eval_rest_r(&model_mg, &clean_instance(TransientType::Custom, -20.0, pm2), 0.1);
        let (km1, pk1) = mm1.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        let (km2, pk2) = mm2.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        assert!((pk1 - (-20.0)).abs() < 0.01 && (pk2 - (-20.0)).abs() < 0.01);
        assert!(mm1[0] - pk1 >= 4.8 && mm2[0] - pk2 >= 4.8);
        assert!(tm2[km2] > tm1[km1] + 2.0, "Magnetar peak should shift later: {} vs {}", tm2[km2], tm1[km1]);
        assert!(mm1.iter().all(|&x| x.is_finite() && x < 90.0));
        assert!(mm2.iter().all(|&x| x.is_finite() && x < 90.0));

        // ShockCooling: tau_tr read cleanly (not from "c"), peak normalized, faint onset
        let model_sc = ParametricModel::new().with_model(SviModelName::ShockCooling);
        let mut ps1 = HashMap::new();
        ps1.insert("n".into(), 0.5);
        ps1.insert("tau_tr".into(), 2.0);
        let mut ps2 = HashMap::new();
        ps2.insert("n".into(), 0.5);
        ps2.insert("tau_tr".into(), 10.0);
        let (ts1, ms1) = eval_rest_r(&model_sc, &clean_instance(TransientType::SupernovaIIb, -17.0, ps1), 0.05);
        let (_ts2, ms2) = eval_rest_r(&model_sc, &clean_instance(TransientType::SupernovaIIb, -17.0, ps2), 0.05);
        let pk_sc1 = ms1.iter().copied().fold(f64::INFINITY, f64::min);
        let pk_sc2 = ms2.iter().copied().fold(f64::INFINITY, f64::min);
        assert!((pk_sc1 - (-17.0)).abs() < 0.01 && (pk_sc2 - (-17.0)).abs() < 0.01);
        assert!(ms1[0] - pk_sc1 >= 4.8 && ms2[0] - pk_sc2 >= 4.8);
        // Larger tau_tr -> brighter later tail
        let idx_10d = ts1.iter().position(|&t| (t - 10.0).abs() < 1e-6).unwrap();
        assert!(ms2[idx_10d] < ms1[idx_10d] - 1.0, "Larger tau_tr should stay brighter at 10 d: {} vs {}", ms2[idx_10d], ms1[idx_10d]);
        assert!(ms1[..=200].iter().all(|&x| x.is_finite() && x < 90.0));
        assert!(ms1.iter().all(|&x| x.is_finite()));
        assert!(!(1..ms1.len()).any(|k| ms1[k] >= 99.0 && ms1[k - 1] < pk_sc1 + 10.0));
        assert!(ms2.iter().all(|&x| x.is_finite() && x < 90.0));
    }

    #[test]
    fn parse_svi_model_name_covers_all_templates_and_narrow_afterglow_peak() {
        assert_eq!(parse_svi_model_name("Bazin"), Some(SviModelName::Bazin));
        assert_eq!(parse_svi_model_name("villar"), Some(SviModelName::Villar));
        assert_eq!(parse_svi_model_name("TDE"), Some(SviModelName::Tde));
        assert_eq!(parse_svi_model_name("arnett"), Some(SviModelName::Arnett));
        assert_eq!(parse_svi_model_name("magnetar"), Some(SviModelName::Magnetar));
        assert_eq!(parse_svi_model_name("ShockCooling"), Some(SviModelName::ShockCooling));
        assert_eq!(parse_svi_model_name("shock_cooling"), Some(SviModelName::ShockCooling));
        assert_eq!(parse_svi_model_name("afterglow"), Some(SviModelName::Afterglow));
        assert_eq!(parse_svi_model_name("MetzgerKN"), Some(SviModelName::MetzgerKN));
        assert_eq!(parse_svi_model_name("unknown_model"), None);

        // Very narrow t_b = 0.02 d afterglow inside 100 d window must peak on its physical ~0.02 d
        // timescale (not stretched to ~6 d by an unscaled 1-day softplus) and stay finite at t = 100 d
        let model = ParametricModel::new().with_model(SviModelName::Afterglow);
        let mut p_narrow = HashMap::new();
        p_narrow.insert("t_b".into(), 0.02);
        p_narrow.insert("alpha1".into(), -0.8);
        p_narrow.insert("alpha2".into(), 1.8);
        let inst = clean_instance(TransientType::Afterglow, -23.0, p_narrow);
        let (t_n, m) = eval_rest_r(&model, &inst, 0.001);
        let (k_n, m_pk) = m
            .iter()
            .enumerate()
            .fold((0, f64::INFINITY), |a, (i, &v)| if v < a.1 { (i, v) } else { a });
        assert!((m_pk - (-23.0)).abs() < 0.01, "Narrow afterglow peak {m_pk} vs -23.0");
        assert!(m[0] - m_pk >= 4.8, "Narrow afterglow onset delta {} < 4.8", m[0] - m_pk);
        assert!(
            t_n[k_n] > 0.005 && t_n[k_n] < 0.10,
            "t_b=0.02 d afterglow should peak near ~0.02 d, got {:.4} d",
            t_n[k_n]
        );
        assert!(m.last().unwrap().is_finite(), "Late-time afterglow overflowed at 100 d");

        // Narrow Gaussian-cutoff ShockCooling at t0 = 6.0 d inside max_phase = 10.0 d (where uniform
        // 256-step grid spacing h = 0.039 d previously stepped across tau_tr = 0.04 d)
        let model_sc_narrow = ParametricModel::new()
            .with_model(SviModelName::ShockCooling)
            .with_max_phase(10.0);
        let mut p_sc = HashMap::new();
        p_sc.insert("t0".into(), 6.0);
        p_sc.insert("n".into(), 0.5);
        p_sc.insert("tau_tr".into(), 0.04);
        let inst_sc = clean_instance(TransientType::SupernovaIIb, -17.5, p_sc);
        let (_, m_sc) = eval_rest_r(&model_sc_narrow, &inst_sc, 0.002);
        let m_sc_pk = m_sc.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            (m_sc_pk - (-17.5)).abs() < 0.01,
            "Narrow offset ShockCooling peak {m_sc_pk} vs -17.5"
        );

        // MetzgerKN cosmological (1 + z) bandwidth compression check: at fixed d_L and fixed
        // rest-frame frequency (g at z = 0 vs r at 1 + z = lambda_r / lambda_g = 6231 / 4770),
        // observed F_nu carries (1 + z), brightening apparent AB mag by -2.5 log10(1 + z).
        let z_bw = 6231.0 / 4770.0 - 1.0;
        let mut kn_p = HashMap::new();
        kn_p.insert("mej".into(), 0.03);
        kn_p.insert("vej".into(), 0.2);
        kn_p.insert("kappa".into(), 1.0);
        let mut kn_z0 = clean_instance(TransientType::Kilonova, -16.0, kn_p.clone());
        kn_z0.d_l = 100.0;
        kn_z0.z = 0.0;
        let mut kn_zz = clean_instance(TransientType::Kilonova, -16.0, kn_p);
        kn_zz.d_l = 100.0;
        kn_zz.z = z_bw;
        let kn_model = ParametricModel::new().with_model(SviModelName::MetzgerKN);
        let ev0 = kn_model
            .evaluate(&kn_z0, &[kn_z0.t_exp + 1.0], &[Band::new("g")])
            .unwrap();
        let evz = kn_model
            .evaluate(
                &kn_zz,
                &[kn_zz.t_exp + 1.0 * (1.0 + z_bw)],
                &[Band::new("r")],
            )
            .unwrap();
        let dm = evz.apparent_mags["r"][0] - ev0.apparent_mags["g"][0];
        let expected_dm = -2.5 * (1.0 + z_bw).log10();
        assert!(
            (dm - expected_dm).abs() < 1e-6,
            "MetzgerKN (1+z) bandwidth factor mismatch: got {dm:.6}, expected {expected_dm:.6}"
        );

        // With physical Korobkin+2012 normalization (4e18 erg/s/g), AT2017gfo-like
        // ejecta (mej=0.04, vej=0.20, kappa=1.0) at 40 Mpc peaks near apparent g/r ~ 17.0-17.8 mag (M ~ -15.5..-16.2).
        let mut kn_gfo = clean_instance(TransientType::Kilonova, -16.0, {
            let mut m = HashMap::new();
            m.insert("mej".into(), 0.04);
            m.insert("vej".into(), 0.20);
            m.insert("kappa".into(), 1.0);
            m
        });
        kn_gfo.d_l = 40.0;
        kn_gfo.z = 0.009;
        let ev_gfo = kn_model
            .evaluate(&kn_gfo, &[kn_gfo.t_exp + 1.0], &[Band::new("r")])
            .unwrap();
        let abs_r = ev_gfo.apparent_mags["r"][0] - 5.0 * (40.0_f64 * 1e5).log10();
        assert!(
            abs_r < -15.3 && abs_r > -16.8,
            "AT2017gfo-scale MetzgerKN r-band abs mag at 1 d out of physical range: {abs_r:.2}"
        );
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
