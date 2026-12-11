//! HEALPix sky indexing and exact ZTF 64-quadrant focal-plane chip-gap geometry.

use std::collections::HashMap;

use crate::types::SkyCoord;

/// Circumscribed great-circle search radius (deg) enclosing all 16 CCD / 64 readout-channel
/// corners of the ZTF camera (`max sqrt(xi^2 + eta^2) ≈ 5.23 deg`; Bellm et al. 2019, Table 1).
pub const ZTF_CIRCUMSCRIBED_RADIUS_DEG: f64 = 5.40;

/// ZTF 4x4 CCD center-to-center spacing along the east-west (`ξ`) tangent axis in degrees
/// ([Bellm et al. 2019, PASP 131, 018002](https://ui.adsabs.harvard.edu/abs/2019PASP..131a8002B/abstract), Table 1).
pub const ZTF_CCD_PITCH_XI_DEG: f64 = 1.860;
/// ZTF 4x4 CCD center-to-center spacing along the north-south (`η`) tangent axis in degrees
/// ([Masci et al. 2019, PASP 131, 018003](https://ui.adsabs.harvard.edu/abs/2019PASP..131a8003M/abstract), Fig. 1).
pub const ZTF_CCD_PITCH_ETA_DEG: f64 = 1.916;
/// Active silicon width of a single ZTF readout quadrant (`ξ` axis) in degrees (`~0.856 deg`).
pub const ZTF_QUAD_WIDTH_XI_DEG: f64 = 0.856;
/// Active silicon height of a single ZTF readout quadrant (`η` axis) in degrees (`~0.858 deg`).
pub const ZTF_QUAD_HEIGHT_ETA_DEG: f64 = 0.858;

/// Map a sky position `target` onto the ZTF 16-CCD / 64-readout-channel (`rcid = 0..63`)
/// focal plane centered at `pointing` via gnomonic tangent-plane projection.
///
/// Returns `Some(rcid)` if `target` falls on active silicon (excluding inter-CCD gaps),
/// or `None` if `target` lies outside the camera footprint or inside an inter-CCD gap.
///
/// Quadrant numbering follows Masci et al. (2019, Fig. 1):
/// - `ccd = row * 4 + col` with `row in 0..4` (South -> North) and `col in 0..4` (East -> West).
/// - `q = rcid % 4` counter-clockwise per CCD: `0` (NE), `1` (NW), `2` (SW), `3` (SE).
pub fn ztf_rcid_at(pointing: &SkyCoord, target: &SkyCoord) -> Option<usize> {
    let ra0 = pointing.ra.to_radians();
    let dec0 = pointing.dec.to_radians();
    let ra = target.ra.to_radians();
    let dec = target.dec.to_radians();

    let (sin_d0, cos_d0) = dec0.sin_cos();
    let (sin_d, cos_d) = dec.sin_cos();
    let (sin_dra, cos_dra) = (ra - ra0).sin_cos();

    let cos_c = sin_d0 * sin_d + cos_d0 * cos_d * cos_dra;
    if cos_c <= 0.0 {
        return None;
    }

    // Gnomonic tangent-plane coordinates in degrees: xi (+East), eta (+North).
    let xi = (cos_d * sin_dra / cos_c).to_degrees();
    let eta = ((cos_d0 * sin_d - sin_d0 * cos_d * cos_dra) / cos_c).to_degrees();

    // Locate CCD column (East -> West: xi_ccd = (1.5 - col) * pitch_xi).
    let col_f = (1.5 - xi / ZTF_CCD_PITCH_XI_DEG).round();
    if !(0.0..=3.0).contains(&col_f) {
        return None;
    }
    let col = col_f as usize;
    let xi_ccd = (1.5 - col as f64) * ZTF_CCD_PITCH_XI_DEG;
    let dx = xi - xi_ccd;
    if dx.abs() > ZTF_QUAD_WIDTH_XI_DEG {
        return None;
    }

    // Locate CCD row (South -> North: eta_ccd = (row - 1.5) * pitch_eta).
    let row_f = (eta / ZTF_CCD_PITCH_ETA_DEG + 1.5).round();
    if !(0.0..=3.0).contains(&row_f) {
        return None;
    }
    let row = row_f as usize;
    let eta_ccd = (row as f64 - 1.5) * ZTF_CCD_PITCH_ETA_DEG;
    let dy = eta - eta_ccd;
    if dy.abs() > ZTF_QUAD_HEIGHT_ETA_DEG {
        return None;
    }

    let q = match (dx >= 0.0, dy >= 0.0) {
        (true, true) => 0,  // NE
        (false, true) => 1, // NW
        (false, false) => 2, // SW
        (true, false) => 3, // SE
    };
    Some((row * 4 + col) * 4 + q)
}

#[derive(Clone, Copy, Debug)]
struct CoarsePixelBound {
    pixel: u64,
    center_xyz: [f64; 3],
    cos_r_pix: f64,
    sin_r_pix: f64,
    r_pix_rad: f64,
}

fn lonlat_to_xyz(ra_deg: f64, dec_deg: f64) -> [f64; 3] {
    let ra = ra_deg.to_radians();
    let dec = dec_deg.to_radians();
    let (sin_d, cos_d) = dec.sin_cos();
    let (sin_a, cos_a) = ra.sin_cos();
    [cos_d * cos_a, cos_d * sin_a, sin_d]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// HEALPix-based spatial index for fast sky-position lookups.
///
/// Maps each HEALPix pixel (at the configured NSIDE) to the list of
/// observation indices whose pointing centers fall within that pixel.
pub struct SpatialIndex {
    nside: u32,
    depth: u8,
    /// Map from HEALPix pixel hash to list of observation indices.
    pixel_map: HashMap<u64, Vec<usize>>,
    /// Exact per-pixel bounding spheres for low-depth (`depth < 3`) cone queries.
    coarse_bounds: Vec<CoarsePixelBound>,
}

impl SpatialIndex {
    /// Build a spatial index from a list of (ra_deg, dec_deg) coordinates.
    ///
    /// Each coordinate is mapped to its HEALPix nested pixel at the given NSIDE.
    pub fn new(coords: &[(f64, f64)], nside: u32) -> Self {
        let depth = nside_to_depth(nside);
        let mut pixel_map: HashMap<u64, Vec<usize>> = HashMap::new();

        for (idx, &(ra_deg, dec_deg)) in coords.iter().enumerate() {
            let pixel = lonlat_to_hash(ra_deg, dec_deg, depth);
            pixel_map.entry(pixel).or_default().push(idx);
        }

        let mut coarse_bounds = Vec::new();
        if depth < 3 {
            coarse_bounds.reserve(pixel_map.len());
            for (&pixel, indices) in &pixel_map {
                let first = coords[indices[0]];
                let center_xyz = lonlat_to_xyz(first.0, first.1);
                let max_angle = indices
                    .iter()
                    .map(|&idx| {
                        let p = lonlat_to_xyz(coords[idx].0, coords[idx].1);
                        dot3(center_xyz, p).clamp(-1.0, 1.0).acos()
                    })
                    .fold(0.0_f64, f64::max)
                    + 1e-7;
                let (sin_r_pix, cos_r_pix) = max_angle.sin_cos();
                coarse_bounds.push(CoarsePixelBound {
                    pixel,
                    center_xyz,
                    cos_r_pix,
                    sin_r_pix,
                    r_pix_rad: max_angle,
                });
            }
        }

        log::debug!(
            "Built HEALPix spatial index: nside={}, depth={}, {} pixels populated",
            nside,
            depth,
            pixel_map.len()
        );

        Self {
            nside,
            depth,
            pixel_map,
            coarse_bounds,
        }
    }

    /// Query all observation indices in the same HEALPix pixel as the given position.
    pub fn query(&self, ra_deg: f64, dec_deg: f64) -> Vec<usize> {
        let pixel = lonlat_to_hash(ra_deg, dec_deg, self.depth);
        self.pixel_map
            .get(&pixel)
            .cloned()
            .unwrap_or_default()
    }

    /// Query observation indices in the pixel and its immediate neighbors.
    pub fn query_with_neighbors(&self, ra_deg: f64, dec_deg: f64) -> Vec<usize> {
        let pixel = lonlat_to_hash(ra_deg, dec_deg, self.depth);
        let neighbors = nested_neighbors(pixel, self.depth);

        let mut result = self.pixel_map.get(&pixel).cloned().unwrap_or_default();
        for nb in neighbors {
            if let Some(indices) = self.pixel_map.get(&nb) {
                result.extend(indices);
            }
        }
        result
    }

    /// Visit every `(pixel_hash, observation_indices)` in a cone around `(ra_deg, dec_deg)`
    /// in the exact traversal order used by `query_cone`, without intermediate allocations.
    pub fn for_each_pixel_in_cone(
        &self,
        ra_deg: f64,
        dec_deg: f64,
        radius_deg: f64,
        mut visit: impl FnMut(u64, &[usize]),
    ) {
        if self.depth < 3 {
            // At low HEALPix depth (<= 192 pixels), prune populated pixels against their
            // exact bounding spheres on S^2 (zero false negatives for any FoV radius).
            let r_rad = radius_deg.clamp(0.0, 180.0).to_radians();
            let (sin_r, cos_r) = r_rad.sin_cos();
            let q_xyz = lonlat_to_xyz(ra_deg, dec_deg);
            for bound in &self.coarse_bounds {
                let sum_r = r_rad + bound.r_pix_rad;
                let overlaps = if sum_r >= std::f64::consts::PI {
                    true
                } else {
                    let cos_thresh = cos_r * bound.cos_r_pix - sin_r * bound.sin_r_pix;
                    dot3(q_xyz, bound.center_xyz) >= cos_thresh - 1e-12
                };
                if overlaps {
                    if let Some(indices) = self.pixel_map.get(&bound.pixel) {
                        visit(bound.pixel, indices);
                    }
                }
            }
            return;
        }

        use cdshealpix::nested::cone_coverage_approx;

        let lon_rad = normalize_lon_rad(ra_deg);
        // Clamp latitude to avoid edge cases at exact poles.
        let lat_rad = dec_deg.to_radians().clamp(
            -std::f64::consts::FRAC_PI_2 + 1e-10,
            std::f64::consts::FRAC_PI_2 - 1e-10,
        );
        let radius_rad = radius_deg.clamp(0.0, 180.0).to_radians();

        let cone_bmoc = cone_coverage_approx(self.depth, lon_rad, lat_rad, radius_rad);

        for pixel_hash in cone_bmoc.flat_iter() {
            if let Some(indices) = self.pixel_map.get(&pixel_hash) {
                visit(pixel_hash, indices);
            }
        }
    }

    /// Iterate over all populated `(pixel_hash, observation_indices)` buckets.
    pub fn pixel_entries(&self) -> impl Iterator<Item = (u64, &[usize])> {
        self.pixel_map
            .iter()
            .map(|(&pixel, indices)| (pixel, indices.as_slice()))
    }

    /// Query observation indices within a cone of given radius around a position.
    ///
    /// Uses `cdshealpix::nested::cone_coverage_approx` to compute the MOC
    /// (Multi-Order Coverage) of the cone, then looks up all observations
    /// whose pointing centers fall in any covered pixel. This correctly
    /// handles arbitrary FoV sizes regardless of NSIDE.
    ///
    /// Falls back to neighbor queries at very low depth (< 3) where the
    /// cone coverage algorithm has numerical issues.
    pub fn query_cone(&self, ra_deg: f64, dec_deg: f64, radius_deg: f64) -> Vec<usize> {
        let mut result = Vec::new();
        self.for_each_pixel_in_cone(ra_deg, dec_deg, radius_deg, |_, indices| {
            result.extend_from_slice(indices);
        });
        result
    }

    /// Number of populated pixels.
    pub fn n_pixels(&self) -> usize {
        self.pixel_map.len()
    }

    /// NSIDE parameter.
    pub fn nside(&self) -> u32 {
        self.nside
    }
}

/// Convert NSIDE to HEALPix depth (order). NSIDE = 2^depth.
fn nside_to_depth(nside: u32) -> u8 {
    assert!(nside.is_power_of_two(), "NSIDE must be a power of 2");
    nside.trailing_zeros() as u8
}

fn normalize_lon_rad(ra_deg: f64) -> f64 {
    let wrapped = ra_deg.rem_euclid(360.0).to_radians();
    wrapped.min(std::f64::consts::TAU - 1e-15).max(0.0)
}

/// Convert (lon_deg, lat_deg) to a HEALPix nested pixel hash.
///
/// Uses the cdshealpix crate for the actual computation.
fn lonlat_to_hash(ra_deg: f64, dec_deg: f64, depth: u8) -> u64 {
    use cdshealpix::nested;
    let ra_rad = normalize_lon_rad(ra_deg);
    let dec_rad = dec_deg
        .to_radians()
        .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
    nested::hash(depth, ra_rad, dec_rad)
}

/// Get the neighboring pixel indices for a nested HEALPix pixel.
fn nested_neighbors(hash: u64, depth: u8) -> Vec<u64> {
    use cdshealpix::compass_point::MainWind;
    use cdshealpix::nested;
    let main_map = nested::neighbours(depth, hash, false);
    let mut result = Vec::with_capacity(8);
    // The MainWind enum has 8 cardinal/intercardinal directions.
    let directions = [
        MainWind::S,
        MainWind::SE,
        MainWind::E,
        MainWind::SW,
        MainWind::NE,
        MainWind::W,
        MainWind::NW,
        MainWind::N,
    ];
    for dir in directions {
        if let Some(nb) = main_map.get(dir) {
            result.push(*nb);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nside_to_depth() {
        assert_eq!(nside_to_depth(1), 0);
        assert_eq!(nside_to_depth(2), 1);
        assert_eq!(nside_to_depth(64), 6);
        assert_eq!(nside_to_depth(1024), 10);
    }

    #[test]
    fn test_spatial_index_basic() {
        // Create a few coordinates and verify they're indexed.
        let coords = vec![
            (10.0, 20.0),
            (10.1, 20.1),
            (180.0, -45.0),
        ];
        let index = SpatialIndex::new(&coords, 64);
        assert!(index.n_pixels() >= 1);

        // Query the first coordinate — should return at least index 0.
        let results = index.query(10.0, 20.0);
        assert!(results.contains(&0));
    }

    #[test]
    fn test_cone_query_covers_fov() {
        // Place observations at RA=0, Dec=0 and RA=1.5, Dec=0 (1.5° apart).
        // A cone query at RA=0 with radius 2° should find both.
        let coords = vec![
            (0.0, 0.0),
            (1.5, 0.0),
            (10.0, 0.0), // far away, should NOT be found
        ];
        let index = SpatialIndex::new(&coords, 64);
        let results = index.query_cone(0.0, 0.0, 2.0);
        assert!(results.contains(&0), "Center point should be found");
        assert!(results.contains(&1), "Point 1.5° away should be found");
        assert!(!results.contains(&2), "Point 10° away should NOT be found");
    }

    #[test]
    fn test_query_returns_nearby() {
        // Two identical points should be in the same pixel.
        let coords = vec![
            (45.0, 30.0),
            (45.0, 30.0),
        ];
        let index = SpatialIndex::new(&coords, 64);
        let results = index.query(45.0, 30.0);
        assert!(results.contains(&0));
        assert!(results.contains(&1));
    }

    #[test]
    fn test_ztf_rcid_at_quadrants_and_chip_gaps() {
        let center = SkyCoord::new(0.2, 0.0);
        // Bore-sight center sits precisely inside the central inter-CCD cross gap (between cols 1/2, rows 1/2).
        assert_eq!(ztf_rcid_at(&center, &center), None);

        // CCD 0 (SE corner, row=0, col=0): xi_ccd = +2.790, eta_ccd = -2.874 -> NE q0 at (+3.22, -2.44)
        //Note across RA = 0/360 wraparound: +3.22 deg East from RA=0.2 is RA=3.42 deg!
        assert_eq!(ztf_rcid_at(&center, &SkyCoord::new(3.42, -2.44)), Some(0));
        assert_eq!(ztf_rcid_at(&center, &SkyCoord::new(2.36, -2.44)), Some(1));
        assert_eq!(ztf_rcid_at(&center, &SkyCoord::new(2.36, -3.30)), Some(2));
        assert_eq!(ztf_rcid_at(&center, &SkyCoord::new(3.42, -3.30)), Some(3));

        // CCD 15 (NW corner, row=3, col=3): xi_ccd = -2.790 (wraps across RA=0 to ~357.4 deg!), eta_ccd = +2.874
        assert_eq!(ztf_rcid_at(&center, &SkyCoord::new(357.84, 3.30)), Some(60));
        assert_eq!(ztf_rcid_at(&center, &SkyCoord::new(356.98, 3.30)), Some(61));
        assert_eq!(ztf_rcid_at(&center, &SkyCoord::new(356.98, 2.44)), Some(62));
        assert_eq!(ztf_rcid_at(&center, &SkyCoord::new(357.84, 2.44)), Some(63));
    }
}
