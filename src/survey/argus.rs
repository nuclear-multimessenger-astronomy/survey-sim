use std::collections::BTreeMap;
use std::fs::File;

use arrow::array::{AsArray, BooleanArray};
use arrow::datatypes::Float64Type;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::instrument::InstrumentConfig;
use crate::types::{Band, SkyCoord};

use super::{Result, SurveyError, SurveyLoader, SurveyObservation};

/// Loads Argus Array observations from parquet files.
///
/// Each parquet file typically corresponds to a single HEALPix pixel of the
/// simulated Argus schedule. Rows where `masked == true` are skipped.
///
/// When `stack_window_s` is set, consecutive exposures at the same sky position
/// within each time window are co-added. The stacked depth improvement uses
/// an interpolation table matching the Argus website science requirements,
/// which account for read-noise-dominated single frames transitioning to
/// sky-noise-limited stacks.
pub struct ArgusLoader {
    parquet_paths: Vec<String>,
    band: String,
    /// Stacking window in seconds. If `None`, no stacking (raw exposures).
    stack_window_s: Option<f64>,
}

impl ArgusLoader {
    /// Construct an Argus Array parquet loader for `parquet_paths` and photometric `band`.
    pub fn new(parquet_paths: Vec<String>, band: &str) -> Self {
        Self {
            parquet_paths,
            band: band.to_string(),
            stack_window_s: None,
        }
    }

    /// Enable co-adding consecutive sub-exposures within each `window_s`-second bin.
    pub fn with_stacking(mut self, window_s: f64) -> Self {
        self.stack_window_s = Some(window_s);
        self
    }
}

/// Intermediate struct for raw observations before stacking.
struct RawObs {
    ra: f64,
    dec: f64,
    mjd: f64,
    limmag: f64,
    seeing: f64,
    exptime: f64,
    airmass: f64,
    sky_brightness: f64,
    healpix: i64,
}

impl SurveyLoader for ArgusLoader {
    fn load(&self) -> Result<Vec<SurveyObservation>> {
        let band = Band::new(&self.band);

        // First pass: read all unmasked observations.
        let mut raw_obs = Vec::new();

        for path in &self.parquet_paths {
            let file = File::open(path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| SurveyError::Parquet(e.to_string()))?;
            let reader = builder
                .build()
                .map_err(|e| SurveyError::Parquet(e.to_string()))?;

            for batch in reader {
                let batch = batch.map_err(|e| SurveyError::Parquet(e.to_string()))?;
                let n = batch.num_rows();

                let ra = batch
                    .column_by_name("ra")
                    .ok_or_else(|| SurveyError::InvalidData("Missing column 'ra'".into()))?
                    .as_primitive::<Float64Type>();
                let dec = batch
                    .column_by_name("dec")
                    .ok_or_else(|| SurveyError::InvalidData("Missing column 'dec'".into()))?
                    .as_primitive::<Float64Type>();
                let epoch = batch
                    .column_by_name("epoch")
                    .ok_or_else(|| SurveyError::InvalidData("Missing column 'epoch'".into()))?
                    .as_primitive::<Float64Type>();
                let limmag = batch
                    .column_by_name("limmag")
                    .ok_or_else(|| SurveyError::InvalidData("Missing column 'limmag'".into()))?
                    .as_primitive::<Float64Type>();
                let seeing = batch
                    .column_by_name("seeing")
                    .ok_or_else(|| SurveyError::InvalidData("Missing column 'seeing'".into()))?
                    .as_primitive::<Float64Type>();
                let exptime = batch
                    .column_by_name("exptime")
                    .ok_or_else(|| SurveyError::InvalidData("Missing column 'exptime'".into()))?
                    .as_primitive::<Float64Type>();
                let alt = batch
                    .column_by_name("alt")
                    .ok_or_else(|| SurveyError::InvalidData("Missing column 'alt'".into()))?
                    .as_primitive::<Float64Type>();
                let sky_brightness = batch
                    .column_by_name("sky_brightness")
                    .ok_or_else(|| {
                        SurveyError::InvalidData("Missing column 'sky_brightness'".into())
                    })?
                    .as_primitive::<Float64Type>();
                let masked = batch
                    .column_by_name("masked")
                    .ok_or_else(|| SurveyError::InvalidData("Missing column 'masked'".into()))?
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .ok_or_else(|| {
                        SurveyError::InvalidData("Column 'masked' is not boolean".into())
                    })?;

                // Try to read healpix column (used for stacking grouping).
                let healpix_col = batch
                    .column_by_name("healpix")
                    .and_then(|c| c.as_any().downcast_ref::<arrow::array::Int64Array>().cloned());

                for i in 0..n {
                    if masked.value(i) {
                        continue;
                    }

                    let alt_deg = alt.value(i);
                    if !alt_deg.is_finite() || alt_deg <= 0.0 {
                        continue;
                    }
                    let alt_rad = alt_deg.to_radians();
                    let airmass = 1.0 / alt_rad.sin();

                    let hpx = healpix_col.as_ref().map_or(0, |c| c.value(i));

                    raw_obs.push(RawObs {
                        ra: ra.value(i),
                        dec: dec.value(i),
                        mjd: epoch.value(i),
                        limmag: limmag.value(i),
                        seeing: seeing.value(i),
                        exptime: exptime.value(i),
                        airmass,
                        sky_brightness: sky_brightness.value(i),
                        healpix: hpx,
                    });
                }
            }
        }

        let n_raw = raw_obs.len();

        let observations = if let Some(window_s) = self.stack_window_s {
            stack_observations(raw_obs, window_s, &band)
        } else {
            // No stacking: emit raw observations.
            raw_obs
                .into_iter()
                .enumerate()
                .map(|(i, o)| SurveyObservation {
                    obs_id: i as u64,
                    coord: SkyCoord::new(o.ra, o.dec),
                    mjd: o.mjd,
                    band: band.clone(),
                    five_sigma_depth: o.limmag,
                    seeing_fwhm: o.seeing,
                    exposure_time: o.exptime,
                    airmass: o.airmass,
                    sky_brightness: o.sky_brightness,
                    night: o.mjd.floor() as i64,
                })
                .collect()
        };

        log::info!(
            "Loaded {} Argus observations from {} parquet file(s) ({} raw, stacking={:?})",
            observations.len(),
            self.parquet_paths.len(),
            n_raw,
            self.stack_window_s,
        );

        Ok(observations)
    }

    fn bands(&self) -> Vec<Band> {
        vec![Band::new(&self.band)]
    }

    fn name(&self) -> &str {
        "Argus Array"
    }

    fn instrument(&self) -> Option<InstrumentConfig> {
        Some(InstrumentConfig::argus())
    }
}

/// Compute depth boost for stacking N Argus exposures.
///
/// Argus 1-second frames are read-noise dominated, so stacking improves
/// faster than the sky-limited `1.25 * log10(N)`. The depth boost is
/// interpolated from the Argus website science requirements (g-band, 5σ):
///
///   N=1 → 0.0, N=60 → 3.2, N=900 → 4.7, N=3600 → 5.5, N=28800 → 6.4
///
/// Uses log-linear interpolation between these anchor points.
fn argus_depth_boost(n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    // (log10(N), depth_boost) from Argus website science requirements.
    // Base depth: 16.8 mag (1-sec, 5σ, science requirement).
    // Requirements: 1min=20.0, 15min=21.5, 1hr=22.3, 1night=23.2
    const TABLE: [(f64, f64); 5] = [
        (0.0, 0.0),       // N=1
        (1.778, 3.2),     // N=60 (1 min): 20.0 - 16.8
        (2.954, 4.7),     // N=900 (15 min): 21.5 - 16.8
        (3.556, 5.5),     // N=3600 (1 hr): 22.3 - 16.8
        (4.459, 6.4),     // N=28800 (1 night): 23.2 - 16.8
    ];

    let log_n = (n as f64).log10();

    // Clamp to table range.
    if log_n >= TABLE[TABLE.len() - 1].0 {
        return TABLE[TABLE.len() - 1].1;
    }

    // Find bracketing interval and interpolate.
    for i in 1..TABLE.len() {
        if log_n <= TABLE[i].0 {
            let frac = (log_n - TABLE[i - 1].0) / (TABLE[i].0 - TABLE[i - 1].0);
            return TABLE[i - 1].1 + frac * (TABLE[i].1 - TABLE[i - 1].1);
        }
    }

    TABLE[TABLE.len() - 1].1
}

/// Group observations by (healpix, time_bin) and co-add within each bin.
///
/// Depth improvement uses `argus_depth_boost(N)`, an interpolation table
/// matching the Argus website science requirements.
///
/// The stacked observation gets:
///   - MJD: midpoint of the window
///   - five_sigma_depth: median single-frame depth + argus_depth_boost(N)
///   - exposure_time: sum of individual exposure times
///   - seeing, airmass, sky_brightness: median of contributing exposures
fn stack_observations(
    mut raw: Vec<RawObs>,
    window_s: f64,
    band: &Band,
) -> Vec<SurveyObservation> {
    let window_days = window_s / 86400.0;

    // Sort by (healpix, mjd) for grouping.
    raw.sort_by(|a, b| {
        a.healpix
            .cmp(&b.healpix)
            .then(a.mjd.partial_cmp(&b.mjd).unwrap_or(std::cmp::Ordering::Equal))
    });

    // Group into deterministic (healpix, time_bin) buckets via BTreeMap.
    let mut groups: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for (i, o) in raw.iter().enumerate() {
        let time_bin = (o.mjd / window_days).floor() as i64;
        groups.entry((o.healpix, time_bin)).or_default().push(i);
    }

    let mut observations = Vec::with_capacity(groups.len());
    let mut obs_id: u64 = 0;

    for (_, indices) in &groups {
        let n = indices.len();
        if n == 0 {
            continue;
        }

        // Compute stacked properties.
        let mjd_mid = {
            let mjd_min = indices.iter().map(|&i| raw[i].mjd).fold(f64::INFINITY, f64::min);
            let mjd_max = indices.iter().map(|&i| raw[i].mjd).fold(f64::NEG_INFINITY, f64::max);
            (mjd_min + mjd_max) / 2.0
        };

        let total_exptime: f64 = indices.iter().map(|&i| raw[i].exptime).sum();

        // Median single-frame depth (sort a copy).
        let mut depths: Vec<f64> = indices.iter().map(|&i| raw[i].limmag).collect();
        depths.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_depth = depths[depths.len() / 2];

        // Stacking depth boost from Argus website science requirements.
        let depth_boost = argus_depth_boost(n);
        let stacked_depth = median_depth + depth_boost;

        // Median seeing, airmass, sky_brightness.
        let median_f64 = |getter: fn(&RawObs) -> f64| -> f64 {
            let mut vals: Vec<f64> = indices.iter().map(|&i| getter(&raw[i])).collect();
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            vals[vals.len() / 2]
        };

        let ra = raw[indices[0]].ra;
        let dec = raw[indices[0]].dec;

        observations.push(SurveyObservation {
            obs_id,
            coord: SkyCoord::new(ra, dec),
            mjd: mjd_mid,
            band: band.clone(),
            five_sigma_depth: stacked_depth,
            seeing_fwhm: median_f64(|o| o.seeing),
            exposure_time: total_exptime,
            airmass: median_f64(|o| o.airmass),
            sky_brightness: median_f64(|o| o.sky_brightness),
            night: mjd_mid.floor() as i64,
        });
        obs_id += 1;
    }

    observations
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use arrow::array::{BooleanArray, Float64Array, Int64Array, RecordBatch};
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use crate::survey::SurveyStore;

    #[test]
    fn test_argus_loader_drops_subhorizon_deterministic_btreemap_and_tile_fov() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ra", DataType::Float64, false),
            Field::new("dec", DataType::Float64, false),
            Field::new("epoch", DataType::Float64, false),
            Field::new("limmag", DataType::Float64, false),
            Field::new("seeing", DataType::Float64, false),
            Field::new("exptime", DataType::Float64, false),
            Field::new("alt", DataType::Float64, false),
            Field::new("sky_brightness", DataType::Float64, false),
            Field::new("masked", DataType::Boolean, false),
            Field::new("healpix", DataType::Int64, false),
        ]));

        // Row 0 & 1: healpix=20, valid alt=45 deg
        // Row 2: healpix=20, sub-horizon alt=-5 deg (must be filtered out!)
        // Row 3: healpix=5, valid alt=60 deg (lower healpix must sort first -> obs_id=0)
        // Row 4: healpix=5, alt=0 deg (horizon boundary -> filtered out!)
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Float64Array::from(vec![120.0, 120.0, 120.0, 40.0, 40.0])),
                Arc::new(Float64Array::from(vec![20.0, 20.0, 20.0, 10.0, 10.0])),
                Arc::new(Float64Array::from(vec![
                    60000.10, 60000.1001, 60000.1002, 60000.20, 60000.2001,
                ])),
                Arc::new(Float64Array::from(vec![16.8, 16.8, 16.8, 17.0, 17.0])),
                Arc::new(Float64Array::from(vec![1.2, 1.2, 1.2, 1.1, 1.1])),
                Arc::new(Float64Array::from(vec![1.0, 1.0, 1.0, 1.0, 1.0])),
                Arc::new(Float64Array::from(vec![45.0, 45.0, -5.0, 60.0, 0.0])),
                Arc::new(Float64Array::from(vec![21.0, 21.0, 21.0, 21.2, 21.2])),
                Arc::new(BooleanArray::from(vec![false, false, false, false, false])),
                Arc::new(Int64Array::from(vec![20, 20, 20, 5, 5])),
            ],
        )
        .expect("build record batch");

        let temp_pq = std::env::temp_dir().join(format!(
            "survey_sim_argus_test_{}.parquet",
            std::process::id()
        ));
        {
            let file = File::create(&temp_pq).expect("create temp parquet");
            let mut writer = ArrowWriter::try_new(file, schema, None).expect("parquet writer");
            writer.write(&batch).expect("write batch");
            writer.close().expect("close writer");
        }

        let loader = ArgusLoader::new(vec![temp_pq.to_string_lossy().into_owned()], "g")
            .with_stacking(900.0);
        let obs = loader.load().expect("load argus parquet");
        let _ = std::fs::remove_file(&temp_pq);

        // Two deterministic stacked buckets: healpix=5 (1 frame -> obs_id=0), healpix=20 (2 frames -> obs_id=1).
        assert_eq!(obs.len(), 2);
        assert_eq!(obs[0].obs_id, 0);
        assert!((obs[0].coord.ra - 40.0).abs() < 1e-9);
        assert!(obs[0].airmass.is_finite() && obs[0].airmass > 1.0);
        assert_eq!(obs[1].obs_id, 1);
        assert!((obs[1].coord.ra - 120.0).abs() < 1e-9);
        assert!((obs[1].exposure_time - 2.0).abs() < 1e-9);

        // Verify per-pseudotelescope tile FoV radius (1.68 deg, ~8.89 deg^2 per Law et al. 2022)
        // while preserving InstrumentConfig::argus().detector.fov_deg2 == 8000.0.
        let inst = loader.instrument().unwrap();
        assert!((inst.detector.fov_deg2 - 8000.0).abs() < 1e-9);
        let store = SurveyStore::new(obs, 64).with_instrument(inst);
        assert!((store.fov_radius_deg - 1.68).abs() < 1e-9);
        assert_eq!(
            store.query(&SkyCoord::new(120.0, 21.0), 60000.0, 60001.0).len(),
            1
        );
        assert!(
            store
                .query(&SkyCoord::new(120.0, 25.0), 60000.0, 60001.0)
                .is_empty(),
            "5 deg offset must fall outside single Argus tile FoV (1.68 deg)"
        );
    }
}
