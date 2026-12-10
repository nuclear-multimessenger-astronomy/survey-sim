use std::collections::HashSet;

use rusqlite::Connection;

use crate::instrument::InstrumentConfig;
use crate::types::{Band, SkyCoord};

use super::{Result, SurveyError, SurveyLoader, SurveyObservation};

/// Loads Rubin Observatory LSST observations from an OpSim SQLite database.
pub struct RubinLoader {
    db_path: String,
    exclude_too: bool,
}

impl RubinLoader {
    /// Construct a Rubin LSST OpSim loader reading from SQLite file `db_path`.
    pub fn new(db_path: &str) -> Self {
        Self {
            db_path: db_path.to_string(),
            exclude_too: false,
        }
    }

    /// Optionally exclude simulated Target-of-Opportunity (ToO / GW / BBH) interrupt visits
    /// via schema-safe inspection of `note`, `scheduler_note`, `observation_reason`, and `target_name`.
    pub fn with_exclude_too(mut self, exclude_too: bool) -> Self {
        self.exclude_too = exclude_too;
        self
    }
}

impl SurveyLoader for RubinLoader {
    fn load(&self) -> Result<Vec<SurveyObservation>> {
        let conn = Connection::open(&self.db_path)?;

        // Determine available table name — OpSim databases use either
        // "observations" or "SummaryAllProps".
        let table = detect_table(&conn)?;
        let cols = detect_columns(&conn, &table)?;

        let band_col = if cols.contains("filter") {
            "filter"
        } else if cols.contains("band") {
            "band"
        } else {
            "filter"
        };

        let mut where_clauses: Vec<&'static str> = Vec::new();
        if self.exclude_too {
            if cols.contains("note") {
                where_clauses.push("LOWER(COALESCE(note, '')) NOT LIKE '%too%'");
            }
            if cols.contains("scheduler_note") {
                where_clauses.push("LOWER(COALESCE(scheduler_note, '')) NOT LIKE '%too%'");
            }
            if cols.contains("observation_reason") {
                where_clauses.push("LOWER(COALESCE(observation_reason, '')) NOT LIKE '%too%'");
            }
            if cols.contains("target_name") {
                where_clauses.push(
                    "UPPER(COALESCE(target_name, '')) NOT LIKE '%TOO%' \
                     AND UPPER(COALESCE(target_name, '')) NOT LIKE '%GW%' \
                     AND UPPER(COALESCE(target_name, '')) NOT LIKE '%BBH%'",
                );
            }
        }

        let where_sql = if where_clauses.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", where_clauses.join(" AND "))
        };

        let query = format!(
            "SELECT observationId, fieldRA, fieldDec, observationStartMJD, \
             {band_col}, fiveSigmaDepth, seeingFwhmEff, visitExposureTime, \
             airmass, skyBrightness, night \
             FROM {table}{where_sql}"
        );

        let mut stmt = conn.prepare(&query)?;
        let observations = stmt
            .query_map([], |row| {
                let obs_id: i64 = row.get(0)?;
                let ra_deg: f64 = row.get(1)?;
                let dec_deg: f64 = row.get(2)?;
                let mjd: f64 = row.get(3)?;
                let band_str: String = row.get(4)?;
                let five_sigma_depth: f64 = row.get(5)?;
                let seeing_fwhm: f64 = row.get(6)?;
                let exposure_time: f64 = row.get(7)?;
                let airmass: f64 = row.get(8)?;
                let sky_brightness: f64 = row.get(9)?;
                let night: i64 = row.get(10)?;

                Ok(SurveyObservation {
                    obs_id: obs_id as u64,
                    coord: SkyCoord::new(ra_deg, dec_deg),
                    mjd,
                    band: Band::new(&band_str),
                    five_sigma_depth,
                    seeing_fwhm,
                    exposure_time,
                    airmass,
                    sky_brightness,
                    night,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        log::info!(
            "Loaded {} Rubin observations from {} (exclude_too={})",
            observations.len(),
            self.db_path,
            self.exclude_too
        );

        Ok(observations)
    }

    fn bands(&self) -> Vec<Band> {
        vec!["u", "g", "r", "i", "z", "y"]
            .into_iter()
            .map(Band::new)
            .collect()
    }

    fn name(&self) -> &str {
        "Rubin LSST"
    }

    fn instrument(&self) -> Option<InstrumentConfig> {
        Some(InstrumentConfig::rubin())
    }
}

/// Detect which table name the OpSim database uses.
fn detect_table(conn: &Connection) -> Result<String> {
    let has_observations: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='observations'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .map(|c| c > 0)?;

    if has_observations {
        return Ok("observations".to_string());
    }

    let has_summary: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='SummaryAllProps'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .map(|c| c > 0)?;

    if has_summary {
        return Ok("SummaryAllProps".to_string());
    }

    Err(SurveyError::InvalidData(
        "No 'observations' or 'SummaryAllProps' table found in OpSim database".into(),
    ))
}

fn detect_columns(conn: &Connection, table: &str) -> Result<HashSet<String>> {
    let pragma = format!("PRAGMA table_info({table})");
    let mut stmt = conn.prepare(&pragma)?;
    let names = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<std::result::Result<HashSet<String>, _>>()?;
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rubin_exclude_too_v4_and_v5_schemas() {
        let dir = std::env::temp_dir().join(format!("rubin_opsim_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // 1. OpSim v5.1 schema (band, scheduler_note, observation_reason, target_name)
        let db_v5 = dir.join("opsim_v5.db");
        {
            let conn = Connection::open(&db_v5).unwrap();
            conn.execute_batch(
                "CREATE TABLE observations (
                    observationId INTEGER, fieldRA REAL, fieldDec REAL, observationStartMJD REAL,
                    band TEXT, fiveSigmaDepth REAL, seeingFwhmEff REAL, visitExposureTime REAL,
                    airmass REAL, skyBrightness REAL, night INTEGER,
                    scheduler_note TEXT, observation_reason TEXT, target_name TEXT
                );
                INSERT INTO observations VALUES (1, 10.0, -20.0, 60500.1, 'r', 24.5, 0.8, 30.0, 1.1, 21.0, 1, 'pair_33, ugrizy', 'science', '');
                INSERT INTO observations VALUES (2, 12.0, -22.0, 60500.2, 'g', 24.7, 0.8, 30.0, 1.1, 21.5, 1, 'DD:ELAISS1', 'ddf', 'ELAISS1');
                INSERT INTO observations VALUES (3, 14.0, -24.0, 60500.3, 'i', 24.2, 0.9, 30.0, 1.2, 20.5, 1, 'ToO, GW_case_A', 'ToO', 'GW190814');
                INSERT INTO observations VALUES (4, 16.0, -26.0, 60500.4, 'z', 23.6, 0.9, 30.0, 1.2, 19.8, 1, 'survey', 'science', 'BBH_alert_01');",
            )
            .unwrap();
        }
        let db_v5_s = db_v5.to_string_lossy().to_string();
        let all_v5 = RubinLoader::new(&db_v5_s).load().unwrap();
        let clean_v5 = RubinLoader::new(&db_v5_s).with_exclude_too(true).load().unwrap();
        assert_eq!(all_v5.len(), 4);
        assert_eq!(clean_v5.len(), 2, "WFD + DDF kept, GW/BBH/ToO visits excluded");
        assert_eq!(clean_v5[0].obs_id, 1);
        assert_eq!(clean_v5[1].obs_id, 2);

        // 2. OpSim v3/v4 schema using `note` column instead of `scheduler_note`
        let db_v4_note = dir.join("opsim_v4_note.db");
        {
            let conn = Connection::open(&db_v4_note).unwrap();
            conn.execute_batch(
                "CREATE TABLE observations (
                    observationId INTEGER, fieldRA REAL, fieldDec REAL, observationStartMJD REAL,
                    filter TEXT, fiveSigmaDepth REAL, seeingFwhmEff REAL, visitExposureTime REAL,
                    airmass REAL, skyBrightness REAL, night INTEGER, note TEXT
                );
                INSERT INTO observations VALUES (10, 30.0, -10.0, 60600.1, 'g', 24.8, 0.7, 30.0, 1.05, 21.8, 2, 'blob_long, gr');
                INSERT INTO observations VALUES (11, 32.0, -12.0, 60600.2, 'r', 24.4, 0.8, 30.0, 1.10, 21.2, 2, 'ToO, LIGO_01');",
            )
            .unwrap();
        }
        let db_v4_note_s = db_v4_note.to_string_lossy().to_string();
        assert_eq!(RubinLoader::new(&db_v4_note_s).load().unwrap().len(), 2);
        let clean_v4_note = RubinLoader::new(&db_v4_note_s).with_exclude_too(true).load().unwrap();
        assert_eq!(clean_v4_note.len(), 1);
        assert_eq!(clean_v4_note[0].obs_id, 10);

        // 3. Minimal SummaryAllProps schema without note/scheduler_note/target_name columns
        let db_v4 = dir.join("opsim_v4.db");
        {
            let conn = Connection::open(&db_v4).unwrap();
            conn.execute_batch(
                "CREATE TABLE SummaryAllProps (
                    observationId INTEGER, fieldRA REAL, fieldDec REAL, observationStartMJD REAL,
                    filter TEXT, fiveSigmaDepth REAL, seeingFwhmEff REAL, visitExposureTime REAL,
                    airmass REAL, skyBrightness REAL, night INTEGER
                );
                INSERT INTO SummaryAllProps VALUES (10, 30.0, -10.0, 60600.1, 'g', 24.8, 0.7, 30.0, 1.05, 21.8, 2);",
            )
            .unwrap();
        }
        let db_v4_s = db_v4.to_string_lossy().to_string();
        let clean_v4 = RubinLoader::new(&db_v4_s).with_exclude_too(true).load().unwrap();
        assert_eq!(clean_v4.len(), 1);
        assert_eq!(clean_v4[0].obs_id, 10);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
