use std::collections::{BTreeMap, HashMap};
use std::io::{BufReader, BufWriter, Read as IoRead, Write as IoWrite};
use std::path::Path;
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;

use hdf5::H5Type;
use rayon::prelude::*;

use crate::instrument::InstrumentConfig;
use crate::types::{Band, SkyCoord};

use super::{Result, SurveyLoader, SurveyObservation};

/// Official ZTF primary + secondary survey grid centers bundled in `ZTF_Fields.txt` (`760bb94`).
static ZTF_FIELD_CENTERS: OnceLock<HashMap<i16, (f64, f64)>> = OnceLock::new();

fn ztf_field_centers() -> &'static HashMap<i16, (f64, f64)> {
    ZTF_FIELD_CENTERS.get_or_init(|| {
        let raw = include_str!("../../python/survey_sim/data/ZTF_Fields.txt");
        let mut map = HashMap::with_capacity(1800);
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('%') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let (Some(id_s), Some(ra_s), Some(dec_s)) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if let (Ok(id), Ok(ra), Ok(dec)) =
                (id_s.parse::<i16>(), ra_s.parse::<f64>(), dec_s.parse::<f64>())
            {
                map.insert(id, (ra, dec));
            }
        }
        map
    })
}

/// Look up the official ZTF camera bore-sight `(ra_deg, dec_deg)` for `field_id`, if present.
pub fn ztf_field_center(field_id: i16) -> Option<(f64, f64)> {
    ztf_field_centers().get(&field_id).copied()
}

/// Circular vector-mean right ascension in `[0, 360)` degrees, avoiding the `180 deg` arithmetic
/// median error when quadrants straddle the `RA = 0 / 360 deg` meridian.
pub fn circular_mean_ra_deg(ras_deg: &[f64]) -> f64 {
    if ras_deg.is_empty() {
        return 0.0;
    }
    let (mut sum_sin, mut sum_cos) = (0.0_f64, 0.0_f64);
    for &ra in ras_deg {
        let (s, c) = ra.to_radians().sin_cos();
        sum_sin += s;
        sum_cos += c;
    }
    if sum_sin.abs() < 1e-12 && sum_cos.abs() < 1e-12 {
        return ras_deg[0].rem_euclid(360.0);
    }
    sum_sin.atan2(sum_cos).to_degrees().rem_euclid(360.0)
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 0 {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    } else {
        vals[n / 2]
    }
}

/// Loads ZTF observations from a CSV observation log.
///
/// Expected columns: obsid, ra, dec, mjd, filter, maglim, seeing, exptime, airmass, skymag, night
pub struct ZtfLoader {
    csv_path: String,
}

impl ZtfLoader {
    /// Construct a ZTF CSV pointing loader reading from `csv_path`.
    pub fn new(csv_path: &str) -> Self {
        Self {
            csv_path: csv_path.to_string(),
        }
    }
}

impl SurveyLoader for ZtfLoader {
    fn load(&self) -> Result<Vec<SurveyObservation>> {
        let mut rdr = csv::Reader::from_path(&self.csv_path)?;
        let mut observations = Vec::new();

        for result in rdr.records() {
            let record = result?;
            let obs = SurveyObservation {
                obs_id: record[0].parse::<u64>().unwrap_or(0),
                coord: SkyCoord::new(
                    record[1].parse::<f64>().unwrap_or(0.0),
                    record[2].parse::<f64>().unwrap_or(0.0),
                ),
                mjd: record[3].parse::<f64>().unwrap_or(0.0),
                band: Band::new(&record[4]),
                five_sigma_depth: record[5].parse::<f64>().unwrap_or(0.0),
                seeing_fwhm: record[6].parse::<f64>().unwrap_or(0.0),
                exposure_time: record[7].parse::<f64>().unwrap_or(30.0),
                airmass: record[8].parse::<f64>().unwrap_or(1.0),
                sky_brightness: record[9].parse::<f64>().unwrap_or(21.0),
                night: record[10].parse::<i64>().unwrap_or(0),
            };
            observations.push(obs);
        }

        log::info!(
            "Loaded {} ZTF observations from {}",
            observations.len(),
            self.csv_path
        );

        Ok(observations)
    }

    fn bands(&self) -> Vec<Band> {
        vec!["g", "r", "i"].into_iter().map(Band::new).collect()
    }

    fn name(&self) -> &str {
        "ZTF"
    }

    fn instrument(&self) -> Option<InstrumentConfig> {
        Some(InstrumentConfig::ztf())
    }
}

// ---------------------------------------------------------------------------
// ZTF HDF5 loader (IRSA TAP per-year files)
// ---------------------------------------------------------------------------

/// Raw CCD-level row matching the HDF5 compound dtype.
#[derive(H5Type, Clone, Debug)]
#[repr(C)]
struct ZtfCcdObs {
    obsjd: f64,
    field: i16,
    rcid: i8,
    ra: f64,
    dec: f64,
    programid: i8,
    expid: i32,
    fid: i8,
    maglimit: f32,
    seeing: f32,
    airmass: f32,
    exptime: f32,
}

/// Loads ZTF observations from IRSA HDF5 files (one or more per-year files).
/// Aggregates quadrant-level rows deterministically into per-exposure observations plus
/// per-quadrant `[f32; 64]` limiting magnitudes.
pub struct ZtfHdf5Loader {
    h5_paths: Vec<String>,
    program_ids: Option<Vec<i8>>,
}

impl ZtfHdf5Loader {
    /// Construct a loader across one or more IRSA per-year ZTF HDF5 pointing files.
    pub fn new(paths: &[&str]) -> Self {
        Self {
            h5_paths: paths.iter().map(|s| s.to_string()).collect(),
            program_ids: None,
        }
    }

    /// Filter exposures/quadrants to the specified ZTF `programid` values (e.g. `1` = MSIP public, `2` = partnership).
    pub fn with_program_ids(mut self, program_ids: Vec<i8>) -> Self {
        self.program_ids = Some(program_ids);
        self
    }

    /// Aggregate CCD-level rows into deterministic per-exposure `SurveyObservation`s and
    /// per-quadrant `[f32; 64]` depths.
    fn aggregate(
        rows: Vec<ZtfCcdObs>,
        program_ids: Option<&[i8]>,
    ) -> (Vec<SurveyObservation>, Vec<[f32; 64]>) {
        let mut groups: BTreeMap<i32, Vec<ZtfCcdObs>> = BTreeMap::new();
        for row in rows {
            if let Some(allowed) = program_ids {
                if !allowed.contains(&row.programid) {
                    continue;
                }
            }
            if !(row.maglimit.is_finite() && row.maglimit > 0.0) {
                continue;
            }
            groups.entry(row.expid).or_default().push(row);
        }

        let mut observations = Vec::with_capacity(groups.len());
        let mut quadrants = Vec::with_capacity(groups.len());

        for (expid, ccds) in groups {
            let first = &ccds[0];
            let obsjd = first.obsjd;
            let fid = first.fid;
            let exptime = first.exptime;

            let (ra, dec) = if let Some(center) = ztf_field_center(first.field) {
                center
            } else {
                let ras: Vec<f64> = ccds.iter().map(|c| c.ra).collect();
                let mut decs: Vec<f64> = ccds.iter().map(|c| c.dec).collect();
                (circular_mean_ra_deg(&ras), median_f64(&mut decs))
            };

            let mut q_depths = [0.0_f32; 64];
            for c in &ccds {
                if (0..64).contains(&c.rcid) && c.maglimit.is_finite() && c.maglimit > 0.0 {
                    let idx = c.rcid as usize;
                    q_depths[idx] = q_depths[idx].max(c.maglimit);
                }
            }

            let mut maglimits: Vec<f64> = ccds.iter().map(|c| c.maglimit as f64).collect();
            let mut seeings: Vec<f64> = ccds.iter().map(|c| c.seeing as f64).collect();
            let mut airmasses: Vec<f64> = ccds.iter().map(|c| c.airmass as f64).collect();

            let maglimit = median_f64(&mut maglimits);
            let seeing = median_f64(&mut seeings);
            let airmass = median_f64(&mut airmasses);

            let band_name = match fid {
                1 => "g",
                2 => "r",
                3 => "i",
                _ => "unknown",
            };

            let mjd = obsjd - 2_400_000.5;
            let night = (obsjd - 0.5).floor() as i64 - 2_400_000;

            observations.push(SurveyObservation {
                obs_id: expid as u64,
                coord: SkyCoord::new(ra, dec),
                mjd,
                band: Band::new(band_name),
                five_sigma_depth: maglimit,
                seeing_fwhm: seeing,
                exposure_time: exptime as f64,
                airmass,
                sky_brightness: 0.0,
                night,
            });
            quadrants.push(q_depths);
        }

        (observations, quadrants)
    }

    /// Load per-exposure observations alongside per-exposure 64-quadrant 5σ depth arrays (`0.0` = missing `rcid`).
    pub fn load_with_quadrants(&self) -> Result<(Vec<SurveyObservation>, Vec<[f32; 64]>)> {
        let file_results: Vec<std::result::Result<Vec<ZtfCcdObs>, String>> = self
            .h5_paths
            .par_iter()
            .map(|path| {
                let file = hdf5::File::open(path).map_err(|e| e.to_string())?;
                let dataset = file.dataset("observations").map_err(|e| e.to_string())?;
                let rows = dataset.read_1d::<ZtfCcdObs>().map_err(|e| e.to_string())?;
                Ok(rows.to_vec())
            })
            .collect();

        let mut all_rows: Vec<ZtfCcdObs> = Vec::new();
        for result in file_results {
            match result {
                Ok(rows) => all_rows.extend(rows),
                Err(e) => return Err(super::SurveyError::InvalidData(e)),
            }
        }

        let (observations, quadrants) =
            Self::aggregate(all_rows, self.program_ids.as_deref());
        log::info!(
            "Aggregated to {} unique exposures from {} HDF5 file(s)",
            observations.len(),
            self.h5_paths.len()
        );

        Ok((observations, quadrants))
    }
}

impl SurveyLoader for ZtfHdf5Loader {
    fn load(&self) -> Result<Vec<SurveyObservation>> {
        self.load_with_quadrants().map(|(obs, _)| obs)
    }

    fn bands(&self) -> Vec<Band> {
        vec!["g", "r", "i"].into_iter().map(Band::new).collect()
    }

    fn name(&self) -> &str {
        "ZTF-HDF5"
    }

    fn instrument(&self) -> Option<InstrumentConfig> {
        Some(InstrumentConfig::ztf())
    }
}

// ---------------------------------------------------------------------------
// ZTF Boom HDF5 loader (monthly per-CCD files from ztf_boom pipeline)
// ---------------------------------------------------------------------------

const BOOM_CACHE_MAGIC: &[u8; 8] = b"ZTFB0003";

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash
}

/// Raw CCD-level row matching the boom HDF5 compound dtype.
#[derive(H5Type, Clone, Debug)]
#[repr(C)]
pub(crate) struct ZtfBoomObs {
    pub obsjd: f64,
    pub field: i16,
    pub rcid: i8,
    pub ra: f64,
    pub dec: f64,
    pub nalertpackets: i16,
    pub programid: i8,
    pub expid: i32,
    pub fid: i8,
    pub scimaglim: f32,
    pub diffmaglim: f32,
    pub sciinpseeing: f32,
    pub difffwhm: f32,
    pub exptime: i16,
}

/// Loads ZTF observations from boom-pipeline monthly HDF5 files.
/// Resolves official field centers from `ZTF_Fields.txt`, filters optional `program_ids`,
/// orders exposures deterministically, and retains compact `[f32; 64]` quadrant depths.
pub struct ZtfBoomLoader {
    h5_paths: Vec<String>,
    program_ids: Option<Vec<i8>>,
    impute_unalerted_quadrants: bool,
}

impl ZtfBoomLoader {
    /// Construct a loader across one or more BOOM-pipeline monthly ZTF HDF5 files.
    pub fn new(paths: &[&str]) -> Self {
        Self {
            h5_paths: paths.iter().map(|s| s.to_string()).collect(),
            program_ids: None,
            impute_unalerted_quadrants: true,
        }
    }

    /// Filter exposures/quadrants to the specified ZTF `programid` values
    /// (e.g. `vec![1, 2]` for public MSIP + partnership per ZTFReST Andreoni et al. 2021,
    /// or `vec![1]` for public archive only per Masci et al. 2019).
    pub fn with_program_ids(mut self, mut program_ids: Vec<i8>) -> Self {
        program_ids.sort_unstable();
        program_ids.dedup();
        self.program_ids = Some(program_ids);
        self
    }

    /// Control whether unalerted quadrants in alert-derived boom HDF5 exposures are
    /// imputed with the exposure median `diffmaglim` when active hardware liveness
    /// is verified in nearby exposures (default `true`).
    pub fn with_impute_unalerted_quadrants(mut self, impute: bool) -> Self {
        self.impute_unalerted_quadrants = impute;
        self
    }

    /// Derive a collision-resistant cache file path incorporating canonical paths, byte sizes,
    /// modification timestamps, and `program_ids` filter settings.
    pub fn cache_path(&self) -> Option<String> {
        if self.h5_paths.is_empty() {
            return None;
        }
        let parent = Path::new(&self.h5_paths[0]).parent()?;
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        hash = fnv1a_update(hash, BOOM_CACHE_MAGIC);

        match self.program_ids {
            None => {
                hash = fnv1a_update(hash, &[0xFF]);
            }
            Some(ref ids) => {
                let mut sorted = ids.clone();
                sorted.sort_unstable();
                sorted.dedup();
                hash = fnv1a_update(hash, &(sorted.len() as u64).to_le_bytes());
                for &pid in &sorted {
                    hash = fnv1a_update(hash, &[pid as u8]);
                }
            }
        }

        hash = fnv1a_update(hash, &[self.impute_unalerted_quadrants as u8]);
        hash = fnv1a_update(hash, &(self.h5_paths.len() as u64).to_le_bytes());
        for p_str in &self.h5_paths {
            let p = Path::new(p_str);
            let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            let canon_bytes = canon.to_string_lossy();
            hash = fnv1a_update(hash, &(canon_bytes.len() as u64).to_le_bytes());
            hash = fnv1a_update(hash, canon_bytes.as_bytes());
            if let Ok(meta) = std::fs::metadata(p) {
                hash = fnv1a_update(hash, &meta.len().to_le_bytes());
                if let Ok(mtime) = meta.modified() {
                    if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                        hash = fnv1a_update(hash, &dur.as_secs().to_le_bytes());
                        hash = fnv1a_update(hash, &dur.subsec_nanos().to_le_bytes());
                    }
                }
            }
        }

        let key = format!("boom_cache_v3_n{}_{:016x}.bin", self.h5_paths.len(), hash);
        Some(parent.join(key).to_string_lossy().to_string())
    }

    /// Save aggregated observations and per-quadrant `[f32; 64]` depths to a v2 binary cache file.
    fn save_cache(
        path: &str,
        obs: &[SurveyObservation],
        quadrants: &[[f32; 64]],
    ) -> std::io::Result<()> {
        let file = std::fs::File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(BOOM_CACHE_MAGIC)?;
        let n = obs.len() as u64;
        w.write_all(&n.to_le_bytes())?;
        for (o, q) in obs.iter().zip(quadrants.iter()) {
            w.write_all(&o.obs_id.to_le_bytes())?;
            w.write_all(&o.coord.ra.to_le_bytes())?;
            w.write_all(&o.coord.dec.to_le_bytes())?;
            w.write_all(&o.mjd.to_le_bytes())?;
            let band_bytes = o.band.0.as_bytes();
            let band_len = band_bytes.len() as u8;
            w.write_all(&[band_len])?;
            w.write_all(band_bytes)?;
            w.write_all(&o.five_sigma_depth.to_le_bytes())?;
            w.write_all(&o.seeing_fwhm.to_le_bytes())?;
            w.write_all(&o.exposure_time.to_le_bytes())?;
            w.write_all(&o.airmass.to_le_bytes())?;
            w.write_all(&o.sky_brightness.to_le_bytes())?;
            w.write_all(&o.night.to_le_bytes())?;
            for &d in q {
                w.write_all(&d.to_le_bytes())?;
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Load aggregated observations and per-quadrant `[f32; 64]` depths from a v2 binary cache file.
    fn load_cache(path: &str) -> std::io::Result<(Vec<SurveyObservation>, Vec<[f32; 64]>)> {
        let file = std::fs::File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != BOOM_CACHE_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stale ZTF boom cache header",
            ));
        }
        let mut buf8 = [0u8; 8];
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf8)?;
        let n = u64::from_le_bytes(buf8) as usize;
        let mut obs = Vec::with_capacity(n);
        let mut quadrants = Vec::with_capacity(n);
        for _ in 0..n {
            r.read_exact(&mut buf8)?;
            let obs_id = u64::from_le_bytes(buf8);
            r.read_exact(&mut buf8)?;
            let ra = f64::from_le_bytes(buf8);
            r.read_exact(&mut buf8)?;
            let dec = f64::from_le_bytes(buf8);
            r.read_exact(&mut buf8)?;
            let mjd = f64::from_le_bytes(buf8);
            let mut band_len_buf = [0u8; 1];
            r.read_exact(&mut band_len_buf)?;
            let band_len = band_len_buf[0] as usize;
            let mut band_bytes = vec![0u8; band_len];
            r.read_exact(&mut band_bytes)?;
            let band = Band::new(&String::from_utf8_lossy(&band_bytes));
            r.read_exact(&mut buf8)?;
            let five_sigma_depth = f64::from_le_bytes(buf8);
            r.read_exact(&mut buf8)?;
            let seeing_fwhm = f64::from_le_bytes(buf8);
            r.read_exact(&mut buf8)?;
            let exposure_time = f64::from_le_bytes(buf8);
            r.read_exact(&mut buf8)?;
            let airmass = f64::from_le_bytes(buf8);
            r.read_exact(&mut buf8)?;
            let sky_brightness = f64::from_le_bytes(buf8);
            r.read_exact(&mut buf8)?;
            let night = i64::from_le_bytes(buf8);
            let mut q = [0.0_f32; 64];
            for slot in &mut q {
                r.read_exact(&mut buf4)?;
                *slot = f32::from_le_bytes(buf4);
            }
            obs.push(SurveyObservation {
                obs_id,
                coord: SkyCoord::new(ra, dec),
                mjd,
                band,
                five_sigma_depth,
                seeing_fwhm,
                exposure_time,
                airmass,
                sky_brightness,
                night,
            });
            quadrants.push(q);
        }
        Ok((obs, quadrants))
    }

    /// Impute `diffmaglim` for zero-alert quadrants using a two-sided +/-3 d hardware liveness
    /// window so unalerted active quadrants are not masked out while dead/offline CCDs stay 0.0.
    pub(crate) fn impute_live_boom_quadrants(
        observations: &[SurveyObservation],
        quadrants: &mut [[f32; 64]],
    ) {
        const HALF_WINDOW_DAYS: f64 = 3.0;
        const MIN_SIDE_OBS: usize = 10;

        let n = observations.len();
        if n == 0 {
            return;
        }

        let orig_active: Vec<u64> = quadrants
            .iter()
            .map(|q| {
                let mut mask = 0_u64;
                for (idx, &d) in q.iter().enumerate() {
                    if d > 0.0 {
                        mask |= 1_u64 << idx;
                    }
                }
                mask
            })
            .collect();

        #[inline]
        fn adjust_counts(counts: &mut [usize; 64], mut mask: u64, delta: isize) {
            while mask != 0 {
                let q = mask.trailing_zeros() as usize;
                counts[q] = (counts[q] as isize + delta) as usize;
                mask &= mask - 1;
            }
        }

        let mut left_counts = [0_usize; 64];
        let mut right_counts = [0_usize; 64];
        let mut left_lo = 0_usize;
        let mut right_hi = 0_usize;

        for i in 0..n {
            let t = observations[i].mjd;
            while left_lo < i && observations[left_lo].mjd < t - HALF_WINDOW_DAYS {
                adjust_counts(&mut left_counts, orig_active[left_lo], -1);
                left_lo += 1;
            }
            while right_hi < n
                && (right_hi <= i || observations[right_hi].mjd <= t + HALF_WINDOW_DAYS)
            {
                adjust_counts(&mut right_counts, orig_active[right_hi], 1);
                right_hi += 1;
            }
            adjust_counts(&mut right_counts, orig_active[i], -1);

            let left_n = i - left_lo;
            let right_n = right_hi.saturating_sub(i + 1);
            let has_left = left_n >= MIN_SIDE_OBS;
            let has_right = right_n >= MIN_SIDE_OBS;

            if has_left || has_right {
                let fill_depth = observations[i].five_sigma_depth as f32;
                if fill_depth.is_finite() && fill_depth > 0.0 {
                    for q in 0..64 {
                        if quadrants[i][q] <= 0.0 {
                            let l_ok = !has_left || left_counts[q] > 0;
                            let r_ok = !has_right || right_counts[q] > 0;
                            if l_ok && r_ok {
                                quadrants[i][q] = fill_depth;
                            }
                        }
                    }
                }
            }

            adjust_counts(&mut left_counts, orig_active[i], 1);
        }
    }

    pub(crate) fn aggregate(
        rows: Vec<ZtfBoomObs>,
        program_ids: Option<&[i8]>,
        impute_unalerted_quadrants: bool,
    ) -> (Vec<SurveyObservation>, Vec<[f32; 64]>) {
        // Group deterministically in chronological (obsjd_sec, field, fid) order.
        let mut groups: BTreeMap<(i64, i16, i8), Vec<ZtfBoomObs>> = BTreeMap::new();
        for row in rows {
            if let Some(allowed) = program_ids {
                if !allowed.contains(&row.programid) {
                    continue;
                }
            }
            if !(row.diffmaglim.is_finite() && row.diffmaglim > 0.0) {
                continue;
            }
            let obsjd_key = (row.obsjd * 86400.0).round() as i64;
            groups
                .entry((obsjd_key, row.field, row.fid))
                .or_default()
                .push(row);
        }

        let mut observations = Vec::with_capacity(groups.len());
        let mut quadrants = Vec::with_capacity(groups.len());

        for (obs_id_counter, ((_obsjd_key, field, fid), ccds)) in
            (0_u64..).zip(groups.into_iter())
        {
            let first = &ccds[0];
            let obsjd = first.obsjd;
            let exptime = first.exptime;

            let (ra, dec) = if let Some(center) = ztf_field_center(field) {
                center
            } else {
                let ras: Vec<f64> = ccds.iter().map(|c| c.ra).collect();
                let mut decs: Vec<f64> = ccds.iter().map(|c| c.dec).collect();
                (circular_mean_ra_deg(&ras), median_f64(&mut decs))
            };

            let mut q_depths = [0.0_f32; 64];
            for c in &ccds {
                if (0..64).contains(&c.rcid) && c.diffmaglim.is_finite() && c.diffmaglim > 0.0 {
                    let idx = c.rcid as usize;
                    q_depths[idx] = q_depths[idx].max(c.diffmaglim);
                }
            }

            let mut diffmaglims: Vec<f64> = ccds.iter().map(|c| c.diffmaglim as f64).collect();
            let mut seeings: Vec<f64> = ccds.iter().map(|c| c.sciinpseeing as f64).collect();

            let maglimit = median_f64(&mut diffmaglims);
            let seeing = median_f64(&mut seeings);

            let band_name = match fid {
                1 => "g",
                2 => "r",
                3 => "i",
                _ => "unknown",
            };

            let mjd = obsjd - 2_400_000.5;
            let night = (obsjd - 0.5).floor() as i64 - 2_400_000;

            observations.push(SurveyObservation {
                obs_id: obs_id_counter,
                coord: SkyCoord::new(ra, dec),
                mjd,
                band: Band::new(band_name),
                five_sigma_depth: maglimit,
                seeing_fwhm: seeing,
                exposure_time: exptime as f64,
                airmass: 1.0,
                sky_brightness: 0.0,
                night,
            });
            quadrants.push(q_depths);
        }

        if impute_unalerted_quadrants {
            Self::impute_live_boom_quadrants(&observations, &mut quadrants);
        }

        (observations, quadrants)
    }

    /// Load aggregated exposures alongside their compact `[f32; 64]` per-quadrant `diffmaglim` table.
    /// Load per-exposure observations alongside per-exposure 64-quadrant 5σ depth arrays (`0.0` = missing `rcid`).
    pub fn load_with_quadrants(&self) -> Result<(Vec<SurveyObservation>, Vec<[f32; 64]>)> {
        let cache_path = self.cache_path();
        if let Some(ref cp) = cache_path {
            if let Ok(cached) = Self::load_cache(cp) {
                log::info!("Loaded {} observations from cache {}", cached.0.len(), cp);
                return Ok(cached);
            }
        }

        let file_results: Vec<std::result::Result<Vec<ZtfBoomObs>, String>> = self
            .h5_paths
            .par_iter()
            .map(|path| {
                let file = hdf5::File::open(path).map_err(|e| e.to_string())?;
                let dataset = file.dataset("observations").map_err(|e| e.to_string())?;
                let rows = dataset.read_1d::<ZtfBoomObs>().map_err(|e| e.to_string())?;
                Ok(rows.to_vec())
            })
            .collect();

        let mut all_rows: Vec<ZtfBoomObs> = Vec::new();
        for result in file_results {
            match result {
                Ok(rows) => all_rows.extend(rows),
                Err(e) => return Err(super::SurveyError::InvalidData(e)),
            }
        }

        let (observations, quadrants) = Self::aggregate(
            all_rows,
            self.program_ids.as_deref(),
            self.impute_unalerted_quadrants,
        );
        log::info!(
            "Aggregated to {} unique exposures from {} boom HDF5 file(s)",
            observations.len(),
            self.h5_paths.len()
        );

        if let Some(ref cp) = cache_path {
            if let Err(e) = Self::save_cache(cp, &observations, &quadrants) {
                log::warn!("Failed to save cache: {}", e);
            } else {
                log::info!("Saved cache to {}", cp);
            }
        }

        Ok((observations, quadrants))
    }
}

impl SurveyLoader for ZtfBoomLoader {
    fn load(&self) -> Result<Vec<SurveyObservation>> {
        self.load_with_quadrants().map(|(obs, _)| obs)
    }

    fn bands(&self) -> Vec<Band> {
        vec!["g", "r", "i"].into_iter().map(Band::new).collect()
    }

    fn name(&self) -> &str {
        "ZTF-Boom"
    }

    fn instrument(&self) -> Option<InstrumentConfig> {
        Some(InstrumentConfig::ztf())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_boom_row(
        obsjd: f64,
        field: i16,
        rcid: i8,
        ra: f64,
        dec: f64,
        programid: i8,
        fid: i8,
        diffmaglim: f32,
    ) -> ZtfBoomObs {
        ZtfBoomObs {
            obsjd,
            field,
            rcid,
            ra,
            dec,
            nalertpackets: 3,
            programid,
            expid: 0,
            fid,
            scimaglim: diffmaglim + 0.3,
            diffmaglim,
            sciinpseeing: 2.0,
            difffwhm: 2.1,
            exptime: 30,
        }
    }

    #[test]
    fn test_ztf_fields_table_and_circular_ra_wraparound() {
        assert_eq!(ztf_field_centers().len(), 1778);
        let (ra1, dec1) = ztf_field_center(1).expect("field 1 present");
        assert!((ra1 - 0.0).abs() < 1e-5 && (dec1 - (-89.05)).abs() < 1e-5);
        let (ra255, dec255) = ztf_field_center(255).expect("field 255 present");
        assert!((ra255 - 75.09111).abs() < 1e-5 && (dec255 - (-24.25)).abs() < 1e-5);

        // Quadrants straddling RA = 0 / 360 deg must average near 0 deg, not 180 deg.
        let mean_ra = circular_mean_ra_deg(&[358.5, 359.5, 0.5, 1.5]);
        assert!(
            mean_ra < 1e-6 || (360.0 - mean_ra) < 1e-6,
            "Circular RA mean across 0/360 wrap gave {mean_ra}"
        );
    }

    #[test]
    fn test_boom_aggregate_program_ids_quadrants_and_deterministic_btreemap() {
        // Exposure A (later JD, field 255, single off-center quadrant rcid=0, program 1)
        // Exposure B (earlier JD, custom non-grid field 9999 straddling RA=0/360, program 2)
        // Exposure C (Caltech private programid=3 -> excluded when program_ids=[1, 2])
        let rows_order_1 = vec![
            mk_boom_row(2_460_001.5, 255, 0, 78.40, -26.75, 1, 2, 20.8),
            mk_boom_row(2_460_000.5, 9999, 10, 359.2, 5.0, 2, 1, 21.1),
            mk_boom_row(2_460_000.5, 9999, 11, 0.8, 5.0, 2, 1, 20.5),
            mk_boom_row(2_460_002.5, 255, 4, 76.40, -26.85, 3, 2, 20.9),
        ];
        let mut rows_order_2 = rows_order_1.clone();
        rows_order_2.reverse();

        let (obs1, q1) = ZtfBoomLoader::aggregate(rows_order_1, Some(&[1, 2]), false);
        let (obs2, q2) = ZtfBoomLoader::aggregate(rows_order_2, Some(&[1, 2]), false);

        assert_eq!(obs1.len(), 2, "programid=3 exposure must be filtered out");
        assert_eq!(obs2.len(), 2);
        for k in 0..2 {
            assert_eq!(obs1[k].obs_id, k as u64);
            assert_eq!(obs1[k].obs_id, obs2[k].obs_id);
            assert!((obs1[k].mjd - obs2[k].mjd).abs() < 1e-12);
            assert_eq!(q1[k], q2[k]);
        }

        // Exposure 0 is chronologically earlier (field 9999 fallback -> circular RA = 0.0 deg)
        assert!(obs1[0].coord.ra < 1e-5 || (360.0 - obs1[0].coord.ra) < 1e-5);
        assert!((q1[0][10] - 21.1).abs() < 1e-5 && (q1[0][11] - 20.5).abs() < 1e-5);
        assert_eq!(q1[0][0], 0.0, "Unpopulated quadrant must remain 0.0");

        // Exposure 1 uses official ZTF_Fields.txt center for field 255 (75.09111, -24.25),
        // NOT the skewed single-quadrant alert coordinate (78.40, -26.75).
        assert!((obs1[1].coord.ra - 75.09111).abs() < 1e-5);
        assert!((obs1[1].coord.dec - (-24.25)).abs() < 1e-5);
        assert!((q1[1][0] - 20.8).abs() < 1e-5 && q1[1][1] == 0.0);
    }

    #[test]
    fn test_boom_cache_path_no_collision_and_v2_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ztf_boom_cache_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let f_a = dir.join("ztf_202001.h5");
        let f_b = dir.join("ztf_202002.h5");
        // Same path string length! Different contents/sizes and program_ids must never collide.
        std::fs::write(&f_a, b"alpha").unwrap();
        std::fs::write(&f_b, b"bravo_longer_payload").unwrap();

        let p_a = f_a.to_string_lossy().to_string();
        let p_b = f_b.to_string_lossy().to_string();
        assert_eq!(p_a.len(), p_b.len());

        let l_a_all = ZtfBoomLoader::new(&[&p_a]);
        let l_b_all = ZtfBoomLoader::new(&[&p_b]);
        let l_a_p1 = ZtfBoomLoader::new(&[&p_a]).with_program_ids(vec![1]);
        let l_a_p12 = ZtfBoomLoader::new(&[&p_a]).with_program_ids(vec![2, 1]);

        let cp_a = l_a_all.cache_path().unwrap();
        let cp_b = l_b_all.cache_path().unwrap();
        let cp_p1 = l_a_p1.cache_path().unwrap();
        let cp_p12 = l_a_p12.cache_path().unwrap();
        let cp_p12_sorted = ZtfBoomLoader::new(&[&p_a])
            .with_program_ids(vec![1, 2])
            .cache_path()
            .unwrap();

        assert_ne!(cp_a, cp_b, "Same-length distinct files must not share cache path");
        assert_ne!(cp_a, cp_p1, "Different program_ids filters must not share cache path");
        assert_ne!(cp_p1, cp_p12);
        assert_eq!(cp_p12, cp_p12_sorted, "program_ids order must normalize cleanly");

        // Verify v2 binary cache roundtrip of observations + [f32; 64] quadrant table.
        let cache_file = dir.join("roundtrip_v2.bin").to_string_lossy().to_string();
        let mut q = [0.0_f32; 64];
        q[7] = 20.65;
        q[63] = 19.95;
        let sample_obs = vec![SurveyObservation {
            obs_id: 42,
            coord: SkyCoord::new(123.45, -12.34),
            mjd: 60123.456,
            band: Band::new("g"),
            five_sigma_depth: 20.65,
            seeing_fwhm: 1.85,
            exposure_time: 30.0,
            airmass: 1.1,
            sky_brightness: 0.0,
            night: 60123,
        }];
        ZtfBoomLoader::save_cache(&cache_file, &sample_obs, &[q]).unwrap();
        let (loaded_obs, loaded_q) = ZtfBoomLoader::load_cache(&cache_file).unwrap();
        assert_eq!(loaded_obs.len(), 1);
        assert_eq!(loaded_obs[0].obs_id, 42);
        assert_eq!(loaded_obs[0].band.0, "g");
        assert_eq!(loaded_q[0][7], 20.65);
        assert_eq!(loaded_q[0][63], 19.95);
        assert_eq!(loaded_q[0][0], 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_boom_liveness_imputation_masks_outage_and_fills_live_quadrants() {
        let mut rows = Vec::new();
        for epoch in 0..120 {
            let jd = 2_460_000.5 + (epoch as f64) * 0.2;
            // Quadrant 0 and 1 are alive throughout; quadrant 2 has an outage across epochs 40..80 (days 8..16).
            rows.push(mk_boom_row(jd, 255, 0, 75.0, -24.25, 1, 2, 20.5));
            if epoch % 2 == 0 {
                rows.push(mk_boom_row(jd, 255, 1, 75.0, -24.25, 1, 2, 20.5));
            }
            if epoch < 40 || epoch > 80 {
                rows.push(mk_boom_row(jd, 255, 2, 75.0, -24.25, 1, 2, 20.5));
            }
        }
        let (_obs, q_imp) = ZtfBoomLoader::aggregate(rows, Some(&[1]), true);
        // Odd index in middle of healthy stretch (epoch 15 -> idx 15) should impute q=1
        assert!((q_imp[15][1] - 20.5).abs() < 1e-5, "Live unalerted q=1 must be imputed");
        // Edge odd index (idx 1) uses forward side window (>= 10 obs) and also imputes q=1
        assert!((q_imp[1][1] - 20.5).abs() < 1e-5, "Right-side window must impute q=1 at idx 1");
        // Mid-outage (epoch 60 -> idx 60) must keep dead q=2 masked at 0.0
        assert_eq!(q_imp[60][2], 0.0, "Offline CCD q=2 during outage must stay masked");
        // Dead never-observed quadrant q=5 must always stay 0.0
        assert_eq!(q_imp[60][5], 0.0);
    }
}
