//! Targeted ToO simulation pipeline.
//!
//! For each GW event, places a kilonova at the event's true sky position and
//! distance, generates synthetic ToO observations from a strategy, and evaluates
//! detection. This solves the fundamental mismatch between isotropic injection
//! (which misses small FoV instruments) and targeted follow-up.

use rayon::prelude::*;

use crate::detection::{
    apply_post_detection_cuts, evaluate_detection_seeded_with_photometry, instance_noise_seed,
    DetectionCriteria, DetectionResult,
};
use crate::lightcurve::cosmology::mw_extinction_av;
use crate::lightcurve::LightcurveModel;
use crate::population::PopulationGenerator;
use crate::survey::observing_scenario::GwEvent;
use crate::survey::too::{TooStrategy, TooTrigger};
use crate::survey::{FocalPlaneFootprint, SurveyObservation, SurveyStore};
use crate::types::{Band, Cosmology, TransientInstance};

/// Result of a ToO simulation for a single GW event.
#[derive(Clone, Debug)]
pub struct TooEventResult {
    /// The GW event.
    pub event: GwEvent,
    /// The generated transient instance.
    pub instance: TransientInstance,
    /// Detection result.
    pub detection: DetectionResult,
    /// Number of ToO observations generated.
    pub n_observations: usize,
}

/// Aggregate result of a ToO simulation campaign.
pub struct TooSimulationResult {
    /// Per-event results.
    pub event_results: Vec<TooEventResult>,
    /// Strategy name.
    pub strategy_name: String,
    /// Total events evaluated.
    pub n_events: usize,
    /// Total detected.
    pub n_detected: usize,
    /// Detection efficiency.
    pub efficiency: f64,
}

impl std::fmt::Display for TooSimulationResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "=== ToO Simulation: {} ===", self.strategy_name)?;
        writeln!(f, "Events evaluated: {}", self.n_events)?;
        writeln!(
            f,
            "Detected: {} ({:.1}%)",
            self.n_detected,
            self.efficiency * 100.0
        )?;

        // Breakdown by type.
        let bns: Vec<_> = self.event_results.iter().filter(|r| r.event.is_bns()).collect();
        let nsbh: Vec<_> = self.event_results.iter().filter(|r| r.event.is_nsbh()).collect();
        let bns_det = bns.iter().filter(|r| r.detection.detected).count();
        let nsbh_det = nsbh.iter().filter(|r| r.detection.detected).count();
        if !bns.is_empty() {
            writeln!(
                f,
                "  BNS: {}/{} ({:.1}%)",
                bns_det,
                bns.len(),
                100.0 * bns_det as f64 / bns.len() as f64
            )?;
        }
        if !nsbh.is_empty() {
            writeln!(
                f,
                "  NSBH: {}/{} ({:.1}%)",
                nsbh_det,
                nsbh.len(),
                100.0 * nsbh_det as f64 / nsbh.len() as f64
            )?;
        }

        // Distance stats for detected events.
        let det_dists: Vec<f64> = self
            .event_results
            .iter()
            .filter(|r| r.detection.detected)
            .map(|r| r.event.distance_mpc)
            .collect();
        if !det_dists.is_empty() {
            let mean_d = det_dists.iter().sum::<f64>() / det_dists.len() as f64;
            let max_d = det_dists.iter().cloned().fold(0.0f64, f64::max);
            writeln!(
                f,
                "  Detected distance: mean={:.0} Mpc, max={:.0} Mpc",
                mean_d, max_d
            )?;
        }

        Ok(())
    }
}

/// Run a targeted ToO simulation for a list of GW events.
///
/// For each event:
/// 1. Generate a KN at the event's true sky position and distance using the
///    provided population generator (to get realistic model parameters).
/// 2. Override the KN's position, distance, and explosion time to match the event.
/// 3. Generate ToO observations from the strategy.
/// 4. Evaluate detection.
///
/// Events are filtered by type (BNS/NSBH only by default).
pub fn run_too_simulation(
    events: &[GwEvent],
    strategy: &dyn TooStrategy,
    population: &dyn PopulationGenerator,
    model: &dyn LightcurveModel,
    criteria: &DetectionCriteria,
    trigger_mjd: f64,
    include_bbh: bool,
) -> TooSimulationResult {
    use rand::SeedableRng;

    let strategy_name = strategy.name().to_string();
    let cosmology = Cosmology::default();

    // Filter to EM-relevant events (BNS + NSBH, optionally BBH).
    let relevant_events: Vec<&GwEvent> = events
        .iter()
        .filter(|e| e.is_bns() || e.is_nsbh() || (include_bbh && e.is_bbh()))
        .collect();

    log::info!(
        "ToO simulation: {} events ({} relevant) with strategy '{}'",
        events.len(),
        relevant_events.len(),
        strategy_name,
    );

    let uses_python = model.requires_gil();
    let supports_batch = model.supports_batch();
    let strategy_inst = strategy.instrument();
    let (footprint, fov_radius_deg) = SurveyStore::footprint_for_instrument(&strategy_inst);
    let unstacked = criteria.stack_windows_s.is_empty();
    let min_phase = model.min_phase_days().max(0.0);

    struct PreparedTooEvent {
        idx: usize,
        event: GwEvent,
        instance: TransientInstance,
        matched_obs: Vec<SurveyObservation>,
        n_observations: usize,
    }

    enum Phase1Event {
        ZeroMatch(usize, TooEventResult),
        NeedsEval(PreparedTooEvent),
    }

    // Phase 1: Generate instances, tile ToO pointings, and filter directly against the strategy footprint
    // in parallel without allocating a per-event HEALPix SurveyStore.
    let phase1: Vec<Phase1Event> = relevant_events
        .par_iter()
        .enumerate()
        .filter_map(|(idx, event)| {
            let mut rng = rand::rngs::SmallRng::seed_from_u64(42 + idx as u64);
            let mut instances = population.generate(1, &mut rng);
            if instances.is_empty() {
                return None;
            }
            let mut instance = instances.remove(0);

            // Override position, Galactic extinction, distance, and timing to match the GW event.
            instance.coord = crate::types::SkyCoord::new(event.ra, event.dec);
            instance.mw_extinction_av = mw_extinction_av(event.ra, event.dec);
            instance.d_l = event.distance_mpc;
            instance.z = cosmology.redshift_from_distance(event.distance_mpc);
            instance.t_exp = trigger_mjd;

            // Store raw GW inclination [0, pi] and equatorial-symmetry-folded [0, pi/2] EM viewing angle
            // (`inclination_EM`) expected by axisymmetric kilonova surrogates (e.g. Bu2026).
            let inc_mod_pi = event.inclination.rem_euclid(std::f64::consts::PI);
            let inc_em = inc_mod_pi.min(std::f64::consts::PI - inc_mod_pi);
            instance
                .model_params
                .insert("inclination".to_string(), event.inclination);
            instance
                .model_params
                .insert("inclination_EM".to_string(), inc_em);

            let trigger = TooTrigger {
                coord: instance.coord,
                trigger_mjd,
                localization_area_deg2: event.area_90,
                distance_mpc: Some(event.distance_mpc),
            };
            let observations = strategy.generate_observations(&trigger, 0);
            let n_observations = observations.len();
            if observations.is_empty() {
                return None;
            }

            let time_window = model.max_phase_days_for_instance(&instance);
            let mjd_min = instance.t_exp;
            let mjd_max = instance.t_exp + time_window * (1.0 + instance.z);
            let t_lo_active = if unstacked {
                instance.t_exp + min_phase * (1.0 + instance.z.max(0.0))
            } else {
                instance.t_exp
            };

            let mut has_active_visit = false;
            let mut matched_obs = Vec::new();
            for obs in observations {
                if obs.mjd < mjd_min || obs.mjd > mjd_max {
                    continue;
                }
                let in_fp = match footprint {
                    FocalPlaneFootprint::Circular => {
                        instance.coord.separation(&obs.coord) <= fov_radius_deg
                    }
                    FocalPlaneFootprint::Ztf64Quadrants => {
                        crate::spatial::ztf_rcid_at(&obs.coord, &instance.coord).is_some()
                    }
                };
                if !in_fp {
                    continue;
                }
                if obs.five_sigma_depth.is_finite()
                    && obs.five_sigma_depth > 0.0
                    && obs.mjd >= t_lo_active
                {
                    has_active_visit = true;
                }
                matched_obs.push(obs);
            }

            if matched_obs.is_empty() || !has_active_visit {
                return Some(Phase1Event::ZeroMatch(
                    idx,
                    TooEventResult {
                        event: (*event).clone(),
                        instance,
                        detection: DetectionResult::non_detected(),
                        n_observations,
                    },
                ));
            }

            Some(Phase1Event::NeedsEval(PreparedTooEvent {
                idx,
                event: (*event).clone(),
                instance,
                matched_obs,
                n_observations,
            }))
        })
        .collect();

    let mut ordered_results: Vec<(usize, TooEventResult)> = Vec::with_capacity(phase1.len());
    let mut pending: Vec<PreparedTooEvent> = Vec::new();
    for item in phase1 {
        match item {
            Phase1Event::ZeroMatch(idx, res) => ordered_results.push((idx, res)),
            Phase1Event::NeedsEval(prep) => pending.push(prep),
        }
    }

    // Phase 2 & 3: Chunked lightcurve evaluation (batched for GPU/JAX models, Rayon for Rust models)
    // followed by Rayon-parallel detection evaluation.
    const EVAL_CHUNK_SIZE: usize = 16_384;
    for chunk in pending.chunks_mut(EVAL_CHUNK_SIZE) {
        let mut evaluated: Vec<(usize, crate::lightcurve::LightcurveEvaluation)> = if supports_batch {
            let inst_refs: Vec<&TransientInstance> =
                chunk.iter().map(|p| &p.instance).collect();
            let times_vecs: Vec<Vec<f64>> = chunk
                .iter()
                .map(|p| p.matched_obs.iter().map(|o| o.mjd).collect())
                .collect();
            let bands_vecs: Vec<Vec<Band>> = chunk
                .iter()
                .map(|p| p.matched_obs.iter().map(|o| o.band.clone()).collect())
                .collect();
            let times_refs: Vec<&[f64]> = times_vecs.iter().map(|t| t.as_slice()).collect();
            let bands_refs: Vec<&[Band]> = bands_vecs.iter().map(|b| b.as_slice()).collect();

            let results = model.batch_evaluate(&inst_refs, &times_refs, &bands_refs);
            results
                .into_iter()
                .enumerate()
                .filter_map(|(pos, res)| res.ok().map(|eval| (pos, eval)))
                .collect()
        } else if uses_python {
            chunk
                .iter()
                .enumerate()
                .filter_map(|(pos, p)| {
                    let times: Vec<f64> = p.matched_obs.iter().map(|o| o.mjd).collect();
                    let bands: Vec<Band> = p.matched_obs.iter().map(|o| o.band.clone()).collect();
                    model
                        .evaluate(&p.instance, &times, &bands)
                        .ok()
                        .map(|eval| (pos, eval))
                })
                .collect()
        } else {
            chunk
                .par_iter()
                .enumerate()
                .filter_map(|(pos, p)| {
                    let times: Vec<f64> = p.matched_obs.iter().map(|o| o.mjd).collect();
                    let bands: Vec<Band> = p.matched_obs.iter().map(|o| o.band.clone()).collect();
                    model
                        .evaluate(&p.instance, &times, &bands)
                        .ok()
                        .map(|eval| (pos, eval))
                })
                .collect()
        };

        let det_results: Vec<(usize, TooEventResult)> = evaluated
            .par_drain(..)
            .map(|(pos, eval)| {
                let p = &chunk[pos];
                let obs_refs: Vec<&SurveyObservation> = p.matched_obs.iter().collect();
                let depths: Vec<f64> = p
                    .matched_obs
                    .iter()
                    .map(|o| o.five_sigma_depth)
                    .collect();
                let sample_seed = instance_noise_seed(42, 0, p.idx);
                let (mut detection, _, _) = evaluate_detection_seeded_with_photometry(
                    &eval,
                    &obs_refs,
                    Some(&depths),
                    criteria,
                    Some(p.instance.t_exp),
                    Some(sample_seed),
                    false,
                );
                apply_post_detection_cuts(&mut detection, &p.instance.coord, criteria, sample_seed);
                (
                    p.idx,
                    TooEventResult {
                        event: p.event.clone(),
                        instance: p.instance.clone(),
                        detection,
                        n_observations: p.n_observations,
                    },
                )
            })
            .collect();

        ordered_results.extend(det_results);
    }

    ordered_results.sort_by_key(|(idx, _)| *idx);
    let event_results: Vec<TooEventResult> =
        ordered_results.into_iter().map(|(_, r)| r).collect();

    let n_events = event_results.len();
    let n_detected = event_results.iter().filter(|r| r.detection.detected).count();
    let efficiency = if n_events > 0 {
        n_detected as f64 / n_events as f64
    } else {
        0.0
    };

    log::info!(
        "ToO simulation complete: {}/{} detected ({:.1}%)",
        n_detected,
        n_events,
        efficiency * 100.0,
    );

    TooSimulationResult {
        event_results,
        strategy_name,
        n_events,
        n_detected,
        efficiency,
    }
}
