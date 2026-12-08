//! Gravitational-wave skymap loading and coverage computation.
//!
//! Supports loading rasterized HEALPix skymaps (fixed NSIDE, nested ordering)
//! from HDF5 files containing PROB, DISTMU, DISTSIGMA, DISTNORM arrays.
//!
//! Use `ligo.skymap.bayestar.rasterize()` in Python to convert multi-order
//! FITS skymaps to this format.

use cdshealpix::nested;
use hdf5;
use rand::Rng;
use thiserror::Error;

use crate::types::{Cosmology, SkyCoord, TransientInstance};

/// Rational Chebyshev complementary error function `erfc(x)` (Cody 1969, Math. Comp. 23, 631),
/// accurate to `< 1e-15` relative error across the entire real line without tail cancellation.
fn erfc_cody(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    let r = if ax <= 0.46875 {
        // |x| <= 0.46875: erfc(x) = 1 - erf(x)
        const A: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-01,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let y = ax * ax;
        let num = (((A[4] * y + A[0]) * y + A[1]) * y + A[2]) * y + A[3];
        let den = (((y + B[0]) * y + B[1]) * y + B[2]) * y + B[3];
        let erf_x = x * (num / den);
        return 1.0 - erf_x;
    } else if ax <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-01,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-08,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut num = C[8];
        for &c in C[..8].iter() {
            num = num * ax + c;
        }
        let mut den = 1.0;
        for &d in D.iter() {
            den = den * ax + d;
        }
        let x_int = (ax * 16.0).floor() / 16.0;
        let del = (ax - x_int) * (ax + x_int);
        (-x_int * x_int).exp() * (-del).exp() * (num / den)
    } else {
        if ax >= 27.0 {
            0.0
        } else {
            const P: [f64; 6] = [
                3.05326634961232344e-01,
                3.60344899949804439e-01,
                1.25781726111229246e-01,
                1.60837851487422766e-02,
                6.58749161529837803e-04,
                1.63153871373020978e-02,
            ];
            const Q: [f64; 5] = [
                2.56852019228982242e00,
                1.87295284992346047e00,
                5.27905102951428412e-01,
                6.05183413124413191e-02,
                2.33520497626869185e-03,
            ];
            let y = 1.0 / (ax * ax);
            let mut num = P[5];
            for &p in P[..5].iter() {
                num = num * y + p;
            }
            let mut den = 1.0;
            for &q in Q.iter() {
                den = den * y + q;
            }
            let ratio = std::f64::consts::FRAC_2_SQRT_PI * 0.5 - y * (num / den);
            let x_int = (ax * 16.0).floor() / 16.0;
            let del = (ax - x_int) * (ax + x_int);
            (-x_int * x_int).exp() * (-del).exp() * (ratio / ax)
        }
    };
    if x < 0.0 {
        2.0 - r
    } else {
        r
    }
}

/// Exact BAYESTAR conditional distance cumulative distribution function `P(0 <= r < d_max | mu, sigma)`
/// under the volume-weighted ansatz `p(r | pixel) ∝ r^2 * Normal(r; mu, sigma)` for `r >= 0`
/// (Singer et al. 2016, ApJS 226, 10, Eqs. 2 & 5; `ligo.skymap.distance.conditional_cdf`).
pub fn bayestar_conditional_cdf(d_max: f64, mu: f64, sigma: f64) -> f64 {
    if !d_max.is_finite() || d_max <= 0.0 || !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return 0.0;
    }

    let u0 = -mu / sigma;
    let u1 = (d_max - mu) / sigma;

    // For extreme negative mu (u0 > 5.0), evaluate the strictly positive rescaled integral
    // `int r^2 exp(-r^2/(2*sigma^2) - u0*r/sigma) dr` by Simpson quadrature to avoid cancellation.
    if u0 > 5.0 {
        let scale = sigma / u0;
        let r_inf = 45.0 * scale;
        let r_top = d_max.min(r_inf);
        let integrate = |upper: f64| -> f64 {
            if upper <= 0.0 {
                return 0.0;
            }
            const N_STEPS: usize = 2048;
            let h = upper / N_STEPS as f64;
            let f = |r: f64| -> f64 {
                let rs = r / sigma;
                r * r * (-0.5 * rs * rs - u0 * rs).exp()
            };
            let mut s = f(0.0) + f(upper);
            for k in 1..N_STEPS {
                let w = if k % 2 == 1 { 4.0 } else { 2.0 };
                s += w * f(k as f64 * h);
            }
            s * (h / 3.0)
        };
        let denom = integrate(r_inf);
        if denom <= 0.0 {
            return 0.0;
        }
        return (integrate(r_top) / denom).clamp(0.0, 1.0);
    }

    let inv_sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt().recip();
    let inv_sqrt_2 = std::f64::consts::FRAC_1_SQRT_2;

    let phi0 = inv_sqrt_2pi * (-0.5 * u0 * u0).exp();
    let phi1 = inv_sqrt_2pi * (-0.5 * u1 * u1).exp();

    // 1 - Phi(u0) = 0.5 * erfc(u0 / sqrt(2))
    let tail0 = 0.5 * erfc_cody(u0 * inv_sqrt_2);

    // Cancellation-free Phi(u1) - Phi(u0) across negative and positive tails (u1 > u0 since d_max > 0).
    let delta_phi = if u0 >= 0.0 {
        0.5 * (erfc_cody(u0 * inv_sqrt_2) - erfc_cody(u1 * inv_sqrt_2))
    } else if u1 <= 0.0 {
        0.5 * (erfc_cody(-u1 * inv_sqrt_2) - erfc_cody(-u0 * inv_sqrt_2))
    } else {
        1.0 - 0.5 * (erfc_cody(-u0 * inv_sqrt_2) + erfc_cody(u1 * inv_sqrt_2))
    };

    let mu2_sig2 = mu * mu + sigma * sigma;
    let denom = mu2_sig2 * tail0 + mu * sigma * phi0;
    if denom <= 0.0 || !denom.is_finite() {
        return 0.0;
    }

    // When d_max << sigma, the closed-form antiderivative subtracts two O(d_max / sigma) terms
    // to recover an O((d_max / sigma)^3) integral; integrate the non-negative density directly.
    let numer = if d_max < 0.05 * sigma {
        const N_SMALL: usize = 64;
        let h = d_max / N_SMALL as f64;
        let pref = inv_sqrt_2pi / sigma;
        let f = |r: f64| -> f64 {
            let u = (r - mu) / sigma;
            pref * r * r * (-0.5 * u * u).exp()
        };
        let mut s = f(0.0) + f(d_max);
        for k in 1..N_SMALL {
            let w = if k % 2 == 1 { 4.0 } else { 2.0 };
            s += w * f(k as f64 * h);
        }
        s * (h / 3.0)
    } else {
        mu2_sig2 * delta_phi + sigma * (mu * phi0 - (mu + d_max) * phi1)
    };

    if !numer.is_finite() {
        return 0.0;
    }
    (numer / denom).clamp(0.0, 1.0)
}

/// Errors from skymap operations.
#[derive(Error, Debug)]
pub enum SkymapError {
    #[error("HDF5 error: {0}")]
    Hdf5(#[from] hdf5::Error),
    #[error("Invalid skymap: {0}")]
    Invalid(String),
}

/// A rasterized HEALPix skymap with optional 3D distance information.
///
/// The probability array is in nested HEALPix ordering at the stored NSIDE.
/// Distance parameters (DISTMU, DISTSIGMA, DISTNORM) follow the
/// `ligo.skymap` convention where the per-pixel distance posterior is
/// proportional to `d^2 * N(d; distmu, distsigma) * distnorm`.
pub struct Skymap {
    /// NSIDE parameter (power of 2).
    pub nside: u32,
    /// HEALPix depth (= log2(nside)).
    pub depth: u8,
    /// Per-pixel probability (sums to 1.0). Nested ordering.
    pub prob: Vec<f64>,
    /// Per-pixel distance mean (Mpc). `None` if 2D-only skymap.
    pub distmu: Option<Vec<f64>>,
    /// Per-pixel distance std (Mpc).
    pub distsigma: Option<Vec<f64>>,
    /// Per-pixel distance normalization.
    pub distnorm: Option<Vec<f64>>,
}

impl Skymap {
    /// Load a rasterized skymap from HDF5.
    ///
    /// Expected format:
    /// - Attribute `nside` (u32)
    /// - Dataset `PROB` (f64 array, length = 12 * nside^2)
    /// - Optional datasets `DISTMU`, `DISTSIGMA`, `DISTNORM`
    pub fn from_hdf5(path: &str) -> Result<Self, SkymapError> {
        let file = hdf5::File::open(path)?;

        let nside: u32 = file.attr("nside")?.read_scalar()?;
        if !nside.is_power_of_two() || nside == 0 {
            return Err(SkymapError::Invalid(format!(
                "NSIDE must be a power of 2, got {}",
                nside
            )));
        }
        let depth = nside.trailing_zeros() as u8;
        let npix = 12 * (nside as usize) * (nside as usize);

        let prob: Vec<f64> = file.dataset("PROB")?.read_raw()?;
        if prob.len() != npix {
            return Err(SkymapError::Invalid(format!(
                "PROB length {} != expected {} for NSIDE={}",
                prob.len(),
                npix,
                nside
            )));
        }

        let distmu = file.dataset("DISTMU").ok().map(|d| d.read_raw::<f64>().ok()).flatten();
        let distsigma = file.dataset("DISTSIGMA").ok().map(|d| d.read_raw::<f64>().ok()).flatten();
        let distnorm = file.dataset("DISTNORM").ok().map(|d| d.read_raw::<f64>().ok()).flatten();

        Ok(Self {
            nside,
            depth,
            prob,
            distmu,
            distsigma,
            distnorm,
        })
    }

    /// Construct a skymap from arrays (e.g. from Python after rasterization).
    pub fn from_arrays(
        nside: u32,
        prob: Vec<f64>,
        distmu: Option<Vec<f64>>,
        distsigma: Option<Vec<f64>>,
        distnorm: Option<Vec<f64>>,
    ) -> Result<Self, SkymapError> {
        if !nside.is_power_of_two() || nside == 0 {
            return Err(SkymapError::Invalid(format!(
                "NSIDE must be a power of 2, got {}",
                nside
            )));
        }
        let depth = nside.trailing_zeros() as u8;
        let npix = 12 * (nside as usize) * (nside as usize);
        if prob.len() != npix {
            return Err(SkymapError::Invalid(format!(
                "PROB length {} != expected {} for NSIDE={}",
                prob.len(), npix, nside
            )));
        }
        if let Some(ref v) = distmu {
            if v.len() != npix {
                return Err(SkymapError::Invalid("DISTMU length mismatch".into()));
            }
        }
        if let Some(ref v) = distsigma {
            if v.len() != npix {
                return Err(SkymapError::Invalid("DISTSIGMA length mismatch".into()));
            }
        }
        if let Some(ref v) = distnorm {
            if v.len() != npix {
                return Err(SkymapError::Invalid("DISTNORM length mismatch".into()));
            }
        }
        Ok(Self { nside, depth, prob, distmu, distsigma, distnorm })
    }

    /// Number of pixels in the skymap.
    pub fn npix(&self) -> usize {
        self.prob.len()
    }

    /// Whether this skymap has 3D distance information.
    pub fn has_distance(&self) -> bool {
        self.distmu.is_some() && self.distsigma.is_some()
    }

    /// Get the probability at a given (ra, dec) in degrees.
    pub fn prob_at(&self, ra_deg: f64, dec_deg: f64) -> f64 {
        let ipix = nested::hash(self.depth, ra_deg.to_radians(), dec_deg.to_radians()) as usize;
        self.prob.get(ipix).copied().unwrap_or(0.0)
    }

    /// Get the pixel index for a given (ra, dec) in degrees.
    pub fn pixel_at(&self, ra_deg: f64, dec_deg: f64) -> usize {
        nested::hash(self.depth, ra_deg.to_radians(), dec_deg.to_radians()) as usize
    }

    pub fn place_instances(
        &self,
        instances: &mut [TransientInstance],
        cosmology: &Cosmology,
        rng: &mut (impl Rng + ?Sized),
    ) {
        let mut cdf = Vec::with_capacity(self.prob.len());
        let mut total = 0.0;
        for p in &self.prob {
            if p.is_finite() && *p > 0.0 {
                total += p;
            }
            cdf.push(total);
        }
        if total <= 0.0 {
            return;
        }
        for inst in instances.iter_mut() {
            let u = rng.random::<f64>() * total;
            let ipix = cdf.partition_point(|c| *c <= u).min(cdf.len() - 1);
            let (lon, lat) =
                nested::sph_coo(self.depth, ipix as u64, rng.random::<f64>(), rng.random::<f64>());
            inst.coord = SkyCoord::new(lon.to_degrees(), lat.to_degrees());
            inst.mw_extinction_av =
                crate::lightcurve::cosmology::mw_extinction_av(inst.coord.ra, inst.coord.dec);
            if let Some(d_l) = self.sample_distance(ipix, rng) {
                inst.d_l = d_l;
                inst.z = cosmology.redshift_from_distance(d_l);
            }
        }
    }

    fn sample_distance(&self, ipix: usize, rng: &mut (impl Rng + ?Sized)) -> Option<f64> {
        let mu = *self.distmu.as_ref()?.get(ipix)?;
        let sigma = *self.distsigma.as_ref()?.get(ipix)?;
        if !(mu.is_finite() && sigma.is_finite() && sigma > 0.0) {
            return None;
        }
        // Exact positive mode of d^2 * exp(-(d - mu)^2 / (2 * sigma^2)) on d > 0:
        // d^2 - mu * d - 2 * sigma^2 = 0.
        let hypot_term = mu.hypot(2.0 * std::f64::consts::SQRT_2 * sigma);
        let d_mode = if mu >= 0.0 {
            0.5 * (mu + hypot_term)
        } else {
            (4.0 * sigma * sigma) / (hypot_term - mu)
        };
        if !(d_mode.is_finite() && d_mode > 0.0) {
            return None;
        }

        let d_lo = (d_mode - 6.0 * sigma).max(0.0);
        let d_hi = if mu >= 0.0 {
            d_mode + 6.0 * sigma
        } else {
            (d_mode + 6.0 * sigma).min(16.0 * d_mode)
        };
        if !(d_hi > d_lo) {
            return None;
        }

        const N: usize = 512;
        let step = (d_hi - d_lo) / N as f64;
        let inv_sig2 = 1.0 / (sigma * sigma);
        let mut cdf = Vec::with_capacity(N);
        let mut total = 0.0;
        for k in 0..N {
            let d = d_lo + (k as f64 + 0.5) * step;
            let ratio = d / d_mode;
            // Normalized to 1.0 at d = d_mode via difference of squares to prevent exp() underflow
            // across extreme positive or negative BAYESTAR DISTMU pixels.
            let delta_exp = -0.5 * (d - d_mode) * (d + d_mode - 2.0 * mu) * inv_sig2;
            let w = ratio * ratio * delta_exp.exp();
            if w.is_finite() && w > 0.0 {
                total += w;
            }
            cdf.push(total);
        }
        if !(total > 0.0) {
            return None;
        }
        let u = rng.random::<f64>() * total;
        let k = cdf.partition_point(|c| *c <= u).min(N - 1);
        Some(d_lo + (k as f64 + rng.random::<f64>()) * step)
    }

    /// Compute the 90% credible area in square degrees.
    pub fn area_90(&self) -> f64 {
        let mut sorted_prob = self.prob.clone();
        sorted_prob.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let mut cum = 0.0;
        let mut n = 0;
        for p in &sorted_prob {
            cum += p;
            n += 1;
            if cum >= 0.9 {
                break;
            }
        }
        let pixel_area_sr = 4.0 * std::f64::consts::PI / (self.npix() as f64);
        let pixel_area_deg2 = pixel_area_sr * (180.0 / std::f64::consts::PI).powi(2);
        n as f64 * pixel_area_deg2
    }

    /// Compute 2D probability covered by a set of HEALPix pixel indices.
    ///
    /// The pixel indices must be in nested ordering at the skymap's NSIDE.
    pub fn prob_in_pixels(&self, pixels: &[usize]) -> f64 {
        pixels.iter().filter_map(|&i| self.prob.get(i)).sum()
    }

    /// Compute 2D probability covered by observations at given (ra, dec) positions
    /// with rectangular footprints of half-width (hw_ra_deg, hw_dec_deg).
    ///
    /// This is the main coverage computation. For each observation, it finds
    /// all HEALPix pixels within the rectangular footprint and sums their
    /// probability (avoiding double-counting).
    pub fn coverage_2d(
        &self,
        obs_ra: &[f64],
        obs_dec: &[f64],
        hw_ra_deg: f64,
        hw_dec_deg: f64,
    ) -> CoverageResult {
        let mut covered = vec![false; self.npix()];
        let radius_deg = (hw_ra_deg * hw_ra_deg + hw_dec_deg * hw_dec_deg).sqrt();

        for (&ra, &dec) in obs_ra.iter().zip(obs_dec.iter()) {
            // Use cone query to find candidate pixels, then filter to rectangle
            let cone = nested::cone_coverage_approx(
                self.depth,
                ra.to_radians(),
                dec.to_radians().clamp(
                    -std::f64::consts::FRAC_PI_2 + 1e-10,
                    std::f64::consts::FRAC_PI_2 - 1e-10,
                ),
                radius_deg.to_radians(),
            );

            let cos_dec = dec.to_radians().cos().max(1e-10);

            for ipix in cone.flat_iter() {
                let (lon, lat) = nested::center(self.depth, ipix);
                let pix_ra = lon.to_degrees();
                let pix_dec = lat.to_degrees();

                // Check rectangular footprint (accounting for cos(dec) in RA)
                let dra = ((pix_ra - ra + 180.0).rem_euclid(360.0) - 180.0).abs();
                let ddec = (pix_dec - dec).abs();

                if dra * cos_dec <= hw_ra_deg && ddec <= hw_dec_deg {
                    covered[ipix as usize] = true;
                }
            }
        }

        let prob_covered: f64 = covered
            .iter()
            .enumerate()
            .filter(|(_, &c)| c)
            .map(|(i, _)| self.prob[i])
            .filter(|p| p.is_finite() && *p > 0.0)
            .sum();

        let pixel_area_sr = 4.0 * std::f64::consts::PI / (self.npix() as f64);
        let pixel_area_deg2 = pixel_area_sr * (180.0 / std::f64::consts::PI).powi(2);
        let area_deg2 = covered.iter().filter(|&&c| c).count() as f64 * pixel_area_deg2;

        CoverageResult {
            prob_2d: prob_covered,
            area_deg2,
            n_pixels: covered.iter().filter(|&&c| c).count(),
            covered,
        }
    }

    /// Compute 3D distance-weighted probability with per-pixel detection horizons.
    ///
    /// Like `coverage_3d`, but each pixel has its own maximum detectable distance.
    /// This supports time-dependent kilonova models where the detection horizon
    /// depends on when each pixel was observed.
    ///
    /// `d_max_per_pixel` must have length == `self.npix()`. Pixels with
    /// `d_max_per_pixel[i] <= 0` are skipped.
    pub fn coverage_3d_variable(
        &self,
        covered: &[bool],
        d_max_per_pixel: &[f64],
        _n_samples: usize,
        _rng: &mut impl Rng,
    ) -> f64 {
        let distmu = match &self.distmu {
            Some(d) => d,
            None => return 0.0,
        };
        let distsigma = match &self.distsigma {
            Some(d) => d,
            None => return 0.0,
        };

        let n = self
            .npix()
            .min(covered.len())
            .min(d_max_per_pixel.len())
            .min(distmu.len())
            .min(distsigma.len());
        let mut prob_3d = 0.0;

        for (i, &is_covered) in covered.iter().enumerate().take(n) {
            let p = self.prob[i];
            if !is_covered || !p.is_finite() || p < 1e-12 {
                continue;
            }
            let d_max = d_max_per_pixel[i];
            if !d_max.is_finite() || d_max <= 0.0 {
                continue;
            }

            let mu = distmu[i];
            let sigma = distsigma[i];
            let cdf = bayestar_conditional_cdf(d_max, mu, sigma);
            prob_3d += p * cdf;
        }

        prob_3d
    }

    /// Combined 2D + 3D coverage from rectangular observations with per-observation
    /// detection horizons.
    ///
    /// Each observation has its own `d_max` (e.g. from a time-dependent kilonova
    /// model evaluated at that observation's time and depth). For pixels covered
    /// by multiple observations, the best (highest) `d_max` is kept — this
    /// corresponds to the observation with the deepest effective sensitivity.
    ///
    /// Returns a `CoverageResult3D` with 2D coverage, the per-pixel best `d_max`,
    /// and the integrated 3D probability.
    pub fn coverage_2d_3d(
        &self,
        obs_ra: &[f64],
        obs_dec: &[f64],
        hw_ra_deg: f64,
        hw_dec_deg: f64,
        obs_d_max: &[f64],
        n_samples: usize,
        rng: &mut impl Rng,
    ) -> CoverageResult3D {
        assert_eq!(obs_ra.len(), obs_dec.len());
        assert_eq!(obs_ra.len(), obs_d_max.len());

        let npix = self.npix();
        let mut best_d_max = vec![0.0_f64; npix];
        let mut covered = vec![false; npix];
        let radius_deg = (hw_ra_deg * hw_ra_deg + hw_dec_deg * hw_dec_deg).sqrt();

        // Phase 1: find covered pixels, keep best d_max per pixel
        for (k, (&ra, &dec)) in obs_ra.iter().zip(obs_dec.iter()).enumerate() {
            let d_max_k = obs_d_max[k];

            let cone = nested::cone_coverage_approx(
                self.depth,
                ra.to_radians(),
                dec.to_radians().clamp(
                    -std::f64::consts::FRAC_PI_2 + 1e-10,
                    std::f64::consts::FRAC_PI_2 - 1e-10,
                ),
                radius_deg.to_radians(),
            );

            let cos_dec = dec.to_radians().cos().max(1e-10);

            for ipix in cone.flat_iter() {
                let (lon, lat) = nested::center(self.depth, ipix);
                let pix_ra = lon.to_degrees();
                let pix_dec = lat.to_degrees();

                let dra = ((pix_ra - ra + 180.0).rem_euclid(360.0) - 180.0).abs();
                let ddec = (pix_dec - dec).abs();

                if dra * cos_dec <= hw_ra_deg && ddec <= hw_dec_deg {
                    let idx = ipix as usize;
                    covered[idx] = true;
                    if d_max_k > best_d_max[idx] {
                        best_d_max[idx] = d_max_k;
                    }
                }
            }
        }

        // 2D statistics
        let prob_2d: f64 = covered
            .iter()
            .enumerate()
            .filter(|(_, &c)| c)
            .map(|(i, _)| self.prob[i])
            .filter(|p| p.is_finite() && *p > 0.0)
            .sum();
        let pixel_area_sr = 4.0 * std::f64::consts::PI / (npix as f64);
        let pixel_area_deg2 = pixel_area_sr * (180.0 / std::f64::consts::PI).powi(2);
        let n_covered = covered.iter().filter(|&&c| c).count();
        let area_deg2 = n_covered as f64 * pixel_area_deg2;

        // Phase 2: 3D MC integration using best d_max per pixel
        let prob_3d = self.coverage_3d_variable(&covered, &best_d_max, n_samples, rng);

        CoverageResult3D {
            prob_2d,
            prob_3d,
            area_deg2,
            n_pixels: n_covered,
            covered,
            best_d_max,
        }
    }

    /// Compute 3D distance-weighted probability for observed pixels.
    ///
    /// Evaluates the exact closed-form BAYESTAR volume-weighted conditional distance integral
    /// `P(0 <= d < d_max_mpc | pixel i)` (Singer et al. 2016, ApJS 226, 10, Eqs. 2 & 5).
    ///
    /// Returns the sum over observed pixels of: `prob[i] * P(d < d_max | pixel i)`.
    pub fn coverage_3d(
        &self,
        covered: &[bool],
        d_max_mpc: f64,
        _n_samples: usize,
        _rng: &mut impl Rng,
    ) -> f64 {
        let distmu = match &self.distmu {
            Some(d) => d,
            None => return 0.0,
        };
        let distsigma = match &self.distsigma {
            Some(d) => d,
            None => return 0.0,
        };

        let n = self
            .npix()
            .min(covered.len())
            .min(distmu.len())
            .min(distsigma.len());
        let mut prob_3d = 0.0;

        for (i, &is_covered) in covered.iter().enumerate().take(n) {
            let p = self.prob[i];
            if !is_covered || !p.is_finite() || p < 1e-12 {
                continue;
            }

            let mu = distmu[i];
            let sigma = distsigma[i];
            let cdf = bayestar_conditional_cdf(d_max_mpc, mu, sigma);
            prob_3d += p * cdf;
        }

        prob_3d
    }
}

/// Result of a combined 2D+3D coverage computation with per-observation horizons.
pub struct CoverageResult3D {
    /// Integrated 2D probability covered.
    pub prob_2d: f64,
    /// Integrated 3D probability (using best per-pixel d_max).
    pub prob_3d: f64,
    /// Sky area covered in square degrees.
    pub area_deg2: f64,
    /// Number of HEALPix pixels covered.
    pub n_pixels: usize,
    /// Per-pixel coverage mask.
    pub covered: Vec<bool>,
    /// Per-pixel best detection horizon (Mpc). 0 if not covered.
    pub best_d_max: Vec<f64>,
}

/// Result of a 2D coverage computation.
pub struct CoverageResult {
    /// Integrated 2D probability covered.
    pub prob_2d: f64,
    /// Sky area covered in square degrees.
    pub area_deg2: f64,
    /// Number of HEALPix pixels covered.
    pub n_pixels: usize,
    /// Per-pixel coverage mask (for use with `coverage_3d`).
    pub covered: Vec<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_skymap_prob_at() {
        // Create a simple skymap with uniform probability
        let nside = 8u32;
        let npix = 12 * (nside as usize) * (nside as usize);
        let prob = vec![1.0 / npix as f64; npix];
        let skymap = Skymap {
            nside,
            depth: nside.trailing_zeros() as u8,
            prob,
            distmu: None,
            distsigma: None,
            distnorm: None,
        };

        // Any position should have the same probability
        let p = skymap.prob_at(45.0, 30.0);
        assert!((p - 1.0 / npix as f64).abs() < 1e-15);
    }

    #[test]
    fn test_area_90() {
        // Uniform skymap: 90% area should be ~90% of full sky
        let nside = 8u32;
        let npix = 12 * (nside as usize) * (nside as usize);
        let prob = vec![1.0 / npix as f64; npix];
        let skymap = Skymap {
            nside,
            depth: nside.trailing_zeros() as u8,
            prob,
            distmu: None,
            distsigma: None,
            distnorm: None,
        };

        let area = skymap.area_90();
        let full_sky = 4.0 * 180.0 * 180.0 / std::f64::consts::PI;
        // Should be close to 90% of full sky
        assert!((area / full_sky - 0.9).abs() < 0.05);
    }

    #[test]
    fn test_coverage_2d_point_source() {
        // Concentrate all probability in one pixel, check coverage
        // Use NSIDE=32 (depth=5), pixel size ~1.83°
        let nside = 32u32;
        let npix = 12 * (nside as usize) * (nside as usize);
        let mut prob = vec![0.0; npix];

        // Put all probability at (180°, 0°)
        let depth = nside.trailing_zeros() as u8;
        let target_pix = nested::hash(depth, std::f64::consts::PI, 0.0) as usize;
        prob[target_pix] = 1.0;

        let skymap = Skymap {
            nside,
            depth,
            prob,
            distmu: None,
            distsigma: None,
            distnorm: None,
        };

        // Observation with ZTF-like footprint (3.5° half-width, larger than pixel)
        let result = skymap.coverage_2d(&[180.0], &[0.0], 3.5, 3.5);
        assert!(
            result.prob_2d > 0.99,
            "Should cover >99% of probability, got {}",
            result.prob_2d
        );

        // Observation far away should cover nothing
        let result_far = skymap.coverage_2d(&[0.0], &[80.0], 3.5, 3.5);
        assert!(
            result_far.prob_2d < 0.01,
            "Should cover <1% of probability, got {}",
            result_far.prob_2d
        );
    }

    #[test]
    fn test_bayestar_conditional_cdf_matches_r2_gaussian_quadrature() {
        // Check against high-resolution numerical quadrature of r^2 * exp(-(r-mu)^2 / (2*sigma^2))
        // across positive, near-zero, and negative BAYESTAR DISTMU regimes (Singer et al. 2016, Eq. 2).
        for &(mu, sigma, d_max) in &[
            (100.0, 60.0, 100.0),
            (100.0, 60.0, 150.0),
            (40.0, 50.0, 80.0),
            (-30.0, 50.0, 60.0),
            (-350.0, 50.0, 40.0),
        ] {
            let analytic = bayestar_conditional_cdf(d_max, mu, sigma);
            let r_top = (mu.max(0.0) + 14.0 * sigma).max(d_max * 4.0);
            let simpson = |upper: f64| -> f64 {
                const N_STEPS: usize = 4000;
                let h = upper / N_STEPS as f64;
                let u0 = -mu / sigma;
                let f = |r: f64| -> f64 {
                    let u = (r - mu) / sigma;
                    r * r * (-0.5 * (u * u - u0 * u0)).exp()
                };
                let mut s = f(0.0) + f(upper);
                for k in 1..N_STEPS {
                    let w = if k % 2 == 1 { 4.0 } else { 2.0 };
                    s += w * f(k as f64 * h);
                }
                s * (h / 3.0)
            };
            let numeric = simpson(d_max) / simpson(r_top);
            assert!(
                (analytic - numeric).abs() < 1e-8,
                "BAYESTAR CDF mismatch for (mu={mu}, sigma={sigma}, d_max={d_max}): analytic={analytic:.12}, numeric={numeric:.12}"
            );

            // Also confirm r^2 volume weighting shifts probability outward vs pure folded Normal!
            if mu == 100.0 && sigma == 60.0 && d_max == 100.0 {
                assert!(
                    analytic < 0.30,
                    "At d_max=mu=100, sigma=60, r^2 weighting must push CDF well below 0.5 (got {analytic:.4})"
                );
            }
        }

        // Small d_max << sigma regime must avoid O(d_max / sigma) subtractive cancellation.
        for &(mu, sigma, d_max) in &[
            (100.0, 60.0, 0.01),
            (100.0, 60.0, 0.001),
            (-249.0, 50.0, 0.01),
        ] {
            let analytic = bayestar_conditional_cdf(d_max, mu, sigma);
            let r_top = mu.max(0.0) + 14.0 * sigma + 4.0 * d_max;
            let peak = mu.max(0.0);
            let simpson = |upper: f64| -> f64 {
                const N_STEPS: usize = 8000;
                let h = upper / N_STEPS as f64;
                let u_peak = (peak - mu) / sigma;
                let f = |r: f64| -> f64 {
                    let u = (r - mu) / sigma;
                    r * r * (-0.5 * (u * u - u_peak * u_peak)).exp()
                };
                let mut s = f(0.0) + f(upper);
                for k in 1..N_STEPS {
                    let w = if k % 2 == 1 { 4.0 } else { 2.0 };
                    s += w * f(k as f64 * h);
                }
                s * (h / 3.0)
            };
            let numeric = simpson(d_max) / simpson(r_top);
            let rel_err = (analytic - numeric).abs() / numeric;
            assert!(
                rel_err < 1e-9,
                "Small-d_max BAYESTAR CDF cancellation for (mu={mu}, sigma={sigma}, d_max={d_max}): analytic={analytic:.6e}, numeric={numeric:.6e}, rel_err={rel_err:.3e}"
            );
        }
    }

    #[test]
    fn test_place_instances_extreme_negative_distmu_no_underflow() {
        use rand::SeedableRng;
        // Steep low-distance BAYESTAR ansatz pixel: mu = -2000 Mpc, sigma = 50 Mpc (mode ~2.5 Mpc, 99.9985% < 20 Mpc).
        let nside = 1u32;
        let npix = 12usize;
        let skymap = Skymap::from_arrays(
            nside,
            vec![1.0 / npix as f64; npix],
            Some(vec![-2000.0; npix]),
            Some(vec![50.0; npix]),
            None,
        )
        .unwrap();

        let cosmo = Cosmology::default();
        let mut rng = rand::rngs::SmallRng::seed_from_u64(7);
        let mut instances: Vec<TransientInstance> = (0..200)
            .map(|_| TransientInstance {
                coord: SkyCoord::new(0.0, 0.0),
                z: 0.45,
                d_l: 2500.0,
                t_exp: 60000.0,
                peak_abs_mag: -16.0,
                transient_type: crate::types::TransientType::Kilonova,
                model_params: std::collections::HashMap::new(),
                mw_extinction_av: 0.0,
                host_extinction_av: 0.0,
            })
            .collect();

        skymap.place_instances(&mut instances, &cosmo, &mut rng);
        assert!(
            instances.iter().all(|inst| inst.d_l > 0.0 && inst.d_l < 40.0 && inst.z < 0.01),
            "Expected all distances placed in steep <40 Mpc posterior, got max d_l = {}",
            instances.iter().map(|i| i.d_l).fold(0.0, f64::max)
        );
    }
}
