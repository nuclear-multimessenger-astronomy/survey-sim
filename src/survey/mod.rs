pub mod argus;
pub mod observing_scenario;
pub mod rubin;
pub mod too;
pub mod ztf;

use crate::instrument::InstrumentConfig;
use crate::spatial::{ztf_rcid_at, SpatialIndex, ZTF_CIRCUMSCRIBED_RADIUS_DEG};
use crate::types::{Band, SkyCoord};
use thiserror::Error;

/// Focal-plane containment geometry applied after coarse HEALPix candidate lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocalPlaneFootprint {
    /// Great-circle cone of radius `SurveyStore::fov_radius_deg`.
    Circular,
    /// ZTF 16-CCD / 64-readout-channel (`rcid = 0..63`) gnomonic tangent-plane active silicon
    /// (~47 deg^2; Bellm et al. 2019, Table 1; Masci et al. 2019, Fig. 1).
    Ztf64Quadrants,
}

#[derive(Error, Debug)]
pub enum SurveyError {
    #[error("Database error: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),
    #[error("HDF5 error: {0}")]
    Hdf5(#[from] hdf5::Error),
    #[error("Parquet error: {0}")]
    Parquet(String),
    #[error("Invalid data: {0}")]
    InvalidData(String),
}

pub type Result<T> = std::result::Result<T, SurveyError>;

/// A single observation from a survey schedule.
#[derive(Clone, Debug)]
pub struct SurveyObservation {
    /// Unique observation ID.
    pub obs_id: u64,
    /// Sky pointing center.
    pub coord: SkyCoord,
    /// Modified Julian Date of observation start.
    pub mjd: f64,
    /// Photometric band.
    pub band: Band,
    /// Five-sigma limiting magnitude.
    pub five_sigma_depth: f64,
    /// Effective seeing FWHM in arcsec.
    pub seeing_fwhm: f64,
    /// Visit exposure time in seconds.
    pub exposure_time: f64,
    /// Airmass at observation.
    pub airmass: f64,
    /// Sky brightness in mag/arcsec^2.
    pub sky_brightness: f64,
    /// Night number (integer).
    pub night: i64,
}

/// Trait for loading survey observations from various formats.
pub trait SurveyLoader: Send + Sync {
    fn load(&self) -> Result<Vec<SurveyObservation>>;
    fn bands(&self) -> Vec<Band>;
    fn name(&self) -> &str;
    /// Return the instrument configuration for this survey, if known.
    fn instrument(&self) -> Option<InstrumentConfig> {
        None
    }
}

/// Spatially-indexed store of survey observations for efficient querying.
pub struct SurveyStore {
    observations: Vec<SurveyObservation>,
    spatial_index: SpatialIndex,
    /// MJD range of the survey.
    pub mjd_min: f64,
    pub mjd_max: f64,
    /// Duration of the survey in years.
    pub duration_years: f64,
    /// Unique bands in the survey.
    pub bands: Vec<Band>,
    /// Instrument configuration, if known.
    pub instrument: Option<InstrumentConfig>,
    /// Field-of-view radius in degrees for cone queries.
    /// Derived from instrument config or set manually.
    pub fov_radius_deg: f64,
    /// Exact focal-plane footprint geometry enforced inside `query`.
    pub footprint: FocalPlaneFootprint,
    /// Optional per-exposure 64-quadrant 5-sigma depth lookup (`0.0` = missing/unsearched `rcid`).
    quadrant_depths: Option<Vec<[f32; 64]>>,
}

impl SurveyStore {
    /// Build a SurveyStore from a list of observations.
    ///
    /// `nside` controls the HEALPix resolution for spatial indexing.
    pub fn new(observations: Vec<SurveyObservation>, nside: u32) -> Self {
        let mjd_min = observations
            .iter()
            .map(|o| o.mjd)
            .fold(f64::INFINITY, f64::min);
        let mjd_max = observations
            .iter()
            .map(|o| o.mjd)
            .fold(f64::NEG_INFINITY, f64::max);
        let duration_years = (mjd_max - mjd_min) / 365.25;

        // Collect unique bands.
        let mut band_set = std::collections::HashSet::new();
        for obs in &observations {
            band_set.insert(obs.band.0.clone());
        }
        let bands: Vec<Band> = band_set.into_iter().map(Band).collect();

        // Build spatial index.
        let coords: Vec<(f64, f64)> = observations
            .iter()
            .map(|o| (o.coord.ra, o.coord.dec))
            .collect();
        let spatial_index = SpatialIndex::new(&coords, nside);

        // Default to Rubin-like 1.75 deg FoV on standard pointing grids (nside >= 8);
        // for ultra-coarse synthetic HEALPix mocks (nside < 8 without an explicit instrument/FoV),
        // scale the default radius to the HEALPix neighbor tile scale.
        let default_fov_deg = if nside >= 8 {
            1.75
        } else {
            let pix_sr = 4.0 * std::f64::consts::PI / (12.0 * (nside as f64).powi(2));
            3.0 * (pix_sr / std::f64::consts::PI).sqrt().to_degrees()
        };

        Self {
            observations,
            spatial_index,
            mjd_min,
            mjd_max,
            duration_years,
            bands,
            instrument: None,
            fov_radius_deg: default_fov_deg,
            footprint: FocalPlaneFootprint::Circular,
            quadrant_depths: None,
        }
    }

    /// Attach an instrument configuration to this store.
    /// Automatically configures the FoV radius and detector focal-plane geometry.
    ///
    /// Note: For the 900-pseudotelescope Argus Array (`detector.fov_deg2 == 8000.0`,
    /// Law et al. 2022, PASP 134, 035003), each pointing row in an Argus schedule corresponds
    /// to a single pseudotelescope tile (`~8.89 deg^2`, circular-equivalent radius `1.68 deg`)
    /// rather than the entire `8,000 deg^2` multiplex dome footprint.
    pub fn with_instrument(mut self, instrument: InstrumentConfig) -> Self {
        let fov_deg2 = instrument.detector.fov_deg2;
        let upper_name = instrument.name.to_ascii_uppercase();
        if upper_name.contains("ARGUS") && fov_deg2 > 1000.0 {
            self.fov_radius_deg = 1.68;
        } else if fov_deg2 > 0.0 {
            self.fov_radius_deg = (fov_deg2 / std::f64::consts::PI).sqrt();
        }
        if upper_name.starts_with("ZTF") {
            self.footprint = FocalPlaneFootprint::Ztf64Quadrants;
        } else {
            self.footprint = FocalPlaneFootprint::Circular;
        }
        self.instrument = Some(instrument);
        self
    }

    /// Set an explicit circular field-of-view radius for spatial cone queries.
    pub fn with_fov_radius(mut self, radius_deg: f64) -> Self {
        self.fov_radius_deg = radius_deg;
        self.footprint = FocalPlaneFootprint::Circular;
        self
    }

    /// Attach a compact per-exposure 64-quadrant (`rcid = 0..63`) limiting-magnitude table.
    /// Entries with `<= 0.0` mark quadrants absent from the exposure / selected survey programs.
    pub fn with_quadrant_depths(mut self, depths: Vec<[f32; 64]>) -> Self {
        assert_eq!(
            depths.len(),
            self.observations.len(),
            "quadrant_depths length ({}) must match observations length ({})",
            depths.len(),
            self.observations.len()
        );
        self.quadrant_depths = Some(depths);
        self
    }

    /// Look up the effective 5-sigma limiting magnitude of observation `idx` at `coord`.
    /// For ZTF 64-quadrant stores, returns the exact populated quadrant depth (or `0.0` on
    /// inter-CCD gaps and missing/unsearched quadrants); otherwise returns `observations[idx].five_sigma_depth`.
    pub fn depth_at(&self, idx: usize, coord: &SkyCoord) -> f64 {
        let obs = &self.observations[idx];
        if self.footprint == FocalPlaneFootprint::Ztf64Quadrants {
            let Some(rcid) = ztf_rcid_at(&obs.coord, coord) else {
                return 0.0;
            };
            if let Some(ref q_table) = self.quadrant_depths {
                let d = q_table[idx][rcid];
                return if d.is_finite() && d > 0.0 { d as f64 } else { 0.0 };
            }
            return obs.five_sigma_depth;
        }
        if let Some(ref q_table) = self.quadrant_depths {
            if let Some(rcid) = ztf_rcid_at(&obs.coord, coord) {
                let d = q_table[idx][rcid];
                return if d.is_finite() && d > 0.0 { d as f64 } else { 0.0 };
            }
            return 0.0;
        }
        obs.five_sigma_depth
    }

    /// Query observations overlapping a sky position within an MJD range.
    ///
    /// Uses MOC cone coverage (`cdshealpix::cone_coverage_approx`) as a fast coarse spatial filter,
    /// followed by exact focal-plane containment (`coord.separation <= fov_radius_deg` for circular
    /// FoVs, or 16-CCD / 64-quadrant active-silicon + populated-quadrant containment for ZTF).
    ///
    /// Returns indices into the observations vector.
    pub fn query(&self, coord: &SkyCoord, mjd_min: f64, mjd_max: f64) -> Vec<usize> {
        let search_radius_deg = match self.footprint {
            FocalPlaneFootprint::Circular => self.fov_radius_deg,
            FocalPlaneFootprint::Ztf64Quadrants => {
                self.fov_radius_deg.max(ZTF_CIRCUMSCRIBED_RADIUS_DEG)
            }
        };
        let candidates =
            self.spatial_index
                .query_cone(coord.ra, coord.dec, search_radius_deg);

        candidates
            .into_iter()
            .filter(|&idx| {
                let obs = &self.observations[idx];
                if obs.mjd < mjd_min || obs.mjd > mjd_max {
                    return false;
                }
                match self.footprint {
                    FocalPlaneFootprint::Circular => {
                        coord.separation(&obs.coord) <= self.fov_radius_deg
                    }
                    FocalPlaneFootprint::Ztf64Quadrants => {
                        let Some(rcid) = ztf_rcid_at(&obs.coord, coord) else {
                            return false;
                        };
                        if let Some(ref q_table) = self.quadrant_depths {
                            let d = q_table[idx][rcid];
                            d.is_finite() && d > 0.0
                        } else {
                            true
                        }
                    }
                }
            })
            .collect()
    }

    /// Query observations overlapping a sky position within an MJD range,
    /// with an explicit circular angular separation filter `radius_deg`.
    pub fn query_with_radius(
        &self,
        coord: &SkyCoord,
        mjd_min: f64,
        mjd_max: f64,
        radius_deg: f64,
    ) -> Vec<usize> {
        if !radius_deg.is_finite() || radius_deg < 0.0 || mjd_max < mjd_min {
            return Vec::new();
        }
        let candidates = self
            .spatial_index
            .query_cone(coord.ra, coord.dec, radius_deg);

        candidates
            .into_iter()
            .filter(|&idx| {
                let obs = &self.observations[idx];
                obs.mjd >= mjd_min
                    && obs.mjd <= mjd_max
                    && coord.separation(&obs.coord) <= radius_deg
            })
            .collect()
    }

    /// Get an observation by index.
    pub fn get(&self, idx: usize) -> &SurveyObservation {
        &self.observations[idx]
    }

    /// Total number of observations.
    pub fn len(&self) -> usize {
        self.observations.len()
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.observations.is_empty()
    }

    /// Number of unique HEALPix pixels with observations.
    pub fn n_pixels(&self) -> usize {
        self.spatial_index.n_pixels()
    }

    /// NSIDE of the spatial index.
    pub fn nside(&self) -> u32 {
        self.spatial_index.nside()
    }

    /// Get all observations (for iteration).
    pub fn observations(&self) -> &[SurveyObservation] {
        &self.observations
    }

    /// Add ToO observations to this store, rebuilding the spatial index.
    ///
    /// Used to inject follow-up observations from a `TooStrategy` into an
    /// existing survey schedule.
    pub fn add_observations(&mut self, new_obs: Vec<SurveyObservation>) {
        if new_obs.is_empty() {
            return;
        }
        if let Some(ref mut q_table) = self.quadrant_depths {
            for o in &new_obs {
                q_table.push([o.five_sigma_depth as f32; 64]);
            }
        }
        let nside = self.spatial_index.nside();
        self.observations.extend(new_obs);

        // Rebuild spatial index and metadata.
        let coords: Vec<(f64, f64)> = self
            .observations
            .iter()
            .map(|o| (o.coord.ra, o.coord.dec))
            .collect();
        self.spatial_index = SpatialIndex::new(&coords, nside);

        self.mjd_min = self
            .observations
            .iter()
            .map(|o| o.mjd)
            .fold(f64::INFINITY, f64::min);
        self.mjd_max = self
            .observations
            .iter()
            .map(|o| o.mjd)
            .fold(f64::NEG_INFINITY, f64::max);
        self.duration_years = (self.mjd_max - self.mjd_min) / 365.25;

        let mut band_set = std::collections::HashSet::new();
        for obs in &self.observations {
            band_set.insert(obs.band.0.clone());
        }
        self.bands = band_set.into_iter().map(Band).collect();
    }

    /// Create a SurveyStore from ToO observations only (no base survey).
    pub fn from_too(
        observations: Vec<SurveyObservation>,
        nside: u32,
        instrument: InstrumentConfig,
    ) -> Self {
        Self::new(observations, nside).with_instrument(instrument)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    fn single_obs(ra: f64, dec: f64, depth: f64) -> SurveyObservation {
        SurveyObservation {
            obs_id: 0,
            coord: SkyCoord::new(ra, dec),
            mjd: 60000.0,
            band: Band::new("r"),
            five_sigma_depth: depth,
            seeing_fwhm: 1.0,
            exposure_time: 30.0,
            airmass: 1.0,
            sky_brightness: 21.0,
            night: 0,
        }
    }

    #[test]
    fn test_rubin_circular_footprint_exact_solid_angle() {
        // Pointing near RA = 0/360 wraparound; Rubin FoV = 9.6 deg^2 (r ≈ 1.7481 deg).
        let rubin = InstrumentConfig::rubin();
        let expected_deg2 = rubin.detector.fov_deg2;
        let store = SurveyStore::new(vec![single_obs(0.4, -15.0, 24.5)], 64).with_instrument(rubin);

        // Sample uniformly inside a local cap [-4 deg, +4 deg] x [sin(-19 deg), sin(-11 deg)]
        // whose exact spherical area is dRA_deg * (sin(dec_hi) - sin(dec_lo)) * (180 / pi).
        let mut rng = SmallRng::seed_from_u64(20261208);
        let sin_lo = (-19.0_f64).to_radians().sin();
        let sin_hi = (-11.0_f64).to_radians().sin();
        let box_area_deg2 = 8.0 * (sin_hi - sin_lo) * (180.0 / std::f64::consts::PI);
        let n_mc = 80_000;
        let mut hits = 0usize;
        for _ in 0..n_mc {
            let ra = (0.4 + rng.random_range(-4.0..4.0_f64)).rem_euclid(360.0);
            let sin_dec = rng.random_range(sin_lo..sin_hi);
            let dec = sin_dec.asin().to_degrees();
            if !store.query(&SkyCoord::new(ra, dec), 59999.0, 60001.0).is_empty() {
                hits += 1;
            }
        }
        let measured_deg2 = box_area_deg2 * (hits as f64 / n_mc as f64);
        assert!(
            (measured_deg2 - expected_deg2).abs() < 0.15,
            "Rubin single-visit area {measured_deg2:.3} deg^2 != expected {expected_deg2:.3} deg^2"
        );
    }

    #[test]
    fn test_ztf_64_quadrant_footprint_solid_angle_and_missing_rcid_masking() {
        let store_full = SurveyStore::new(vec![single_obs(359.7, 12.0, 20.6)], 64)
            .with_instrument(InstrumentConfig::ztf());

        let mut rng = SmallRng::seed_from_u64(20261209);
        let sin_lo = 6.0_f64.to_radians().sin();
        let sin_hi = 18.0_f64.to_radians().sin();
        let box_area_deg2 = 12.0 * (sin_hi - sin_lo) * (180.0 / std::f64::consts::PI);
        let n_mc = 100_000;
        let mut hits_full = 0usize;
        for _ in 0..n_mc {
            let ra = (359.7 + rng.random_range(-6.0..6.0_f64)).rem_euclid(360.0);
            let dec = rng.random_range(sin_lo..sin_hi).asin().to_degrees();
            if !store_full.query(&SkyCoord::new(ra, dec), 59999.0, 60001.0).is_empty() {
                hits_full += 1;
            }
        }
        let area_full = box_area_deg2 * (hits_full as f64 / n_mc as f64);
        assert!(
            (46.2..=47.5).contains(&area_full),
            "ZTF 64-quadrant active area {area_full:.3} deg^2 outside Bellm+2019 ~46.85 deg^2 band"
        );

        // Partial exposure with only 16 of 64 quadrants populated must cut accepted area by ~4x
        // and return per-quadrant depth via depth_at.
        let mut q_depths = [0.0_f32; 64];
        for rcid in 0..16 {
            q_depths[rcid] = 20.0 + 0.05 * (rcid as f32);
        }
        let store_partial = SurveyStore::new(vec![single_obs(0.2, 0.0, 20.6)], 64)
            .with_instrument(InstrumentConfig::ztf())
            .with_quadrant_depths(vec![q_depths]);

        // rcid = 0 (SE CCD, NE quadrant) is populated with depth 20.0; rcid = 60 (NW CCD) is 0.0 (rejected).
        let c_rc0 = SkyCoord::new(3.42, -2.44);
        let c_rc60 = SkyCoord::new(357.84, 3.30);
        assert_eq!(store_partial.query(&c_rc0, 59999.0, 60001.0), vec![0]);
        assert!((store_partial.depth_at(0, &c_rc0) - 20.0).abs() < 1e-5);
        assert!(store_partial.query(&c_rc60, 59999.0, 60001.0).is_empty());
        assert_eq!(store_partial.depth_at(0, &c_rc60), 0.0);
        // Central inter-CCD chip gap at (0.2, 0.0) also has zero effective depth.
        assert_eq!(store_partial.depth_at(0, &SkyCoord::new(0.2, 0.0)), 0.0);
    }

    #[test]
    fn test_query_with_radius_wide_cone() {
        // At nside=64, 1-ring HEALPix neighbors span only ~1.8 deg; verify query_with_radius
        // uses query_cone so an observation 6.5 deg away is found when radius_deg = 8.0.
        let store = SurveyStore::new(vec![single_obs(120.0, 10.0, 22.0)], 64);
        let target_in = SkyCoord::new(120.0, 16.5);
        let target_out = SkyCoord::new(120.0, 19.0);
        assert_eq!(
            store.query_with_radius(&target_in, 59999.0, 60001.0, 8.0),
            vec![0]
        );
        assert!(store
            .query_with_radius(&target_out, 59999.0, 60001.0, 8.0)
            .is_empty());
    }
}
