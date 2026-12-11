//! Light-curve model traits, cosmological distance/dust corrections, and native implementations.

/// Relativistic GRB afterglow blast-wave radiation model wrapping the `blastwave` crate.
pub mod blastwave_model;
/// Flat ΛCDM cosmological distances, Planck Galactic extinction, CCM89 host dust, and K-corrections.
pub mod cosmology;
pub mod kcorrection;
/// Fast native Rust parametric and 300-shell Metzger kilonova models.
pub mod parametric;
/// Rust-to-Python callback helper converting `(times, mags)` results into `LightcurveEvaluation`.
pub mod python_model;

use std::collections::HashMap;

use thiserror::Error;

use crate::types::{Band, TransientInstance, TransientType};

/// Errors raised during light-curve model evaluation.
#[derive(Error, Debug)]
pub enum LightcurveError {
    /// Model failed to compute fluxes/magnitudes (e.g. hydro failure or out-of-domain parameters).
    #[error("Model evaluation failed: {0}")]
    EvaluationFailed(String),
    /// Caller supplied incomplete or physically invalid model parameters.
    #[error("Invalid parameters: {0}")]
    InvalidParameters(String),
    /// Error propagated from a Python callback `.predict()` or `.batch_evaluate_arrays()`.
    #[error("Python callback error: {0}")]
    PythonError(String),
}

/// Convenience `Result` alias for light-curve evaluations.
pub type Result<T> = std::result::Result<T, LightcurveError>;

/// Result of evaluating a lightcurve model at specific times and bands.
#[derive(Clone, Debug)]
pub struct LightcurveEvaluation {
    /// Apparent magnitudes per band. Key = band name, Value = magnitudes at each time.
    pub apparent_mags: HashMap<String, Vec<f64>>,
    /// Observation times (MJD) corresponding to the magnitude arrays.
    pub times_mjd: Vec<f64>,
}

/// Trait for lightcurve model evaluation.
pub trait LightcurveModel: Send + Sync {
    /// Evaluate the lightcurve model for a transient instance at given times and bands.
    ///
    /// Returns apparent magnitudes at the observer frame.
    fn evaluate(
        &self,
        instance: &TransientInstance,
        times_mjd: &[f64],
        bands: &[Band],
    ) -> Result<LightcurveEvaluation>;

    /// Whether this model requires Python GIL (i.e., cannot be parallelized with rayon).
    fn requires_gil(&self) -> bool {
        false
    }

    /// Whether this model supports batch evaluation (e.g., GPU-vectorized via JAX vmap).
    fn supports_batch(&self) -> bool {
        false
    }

    /// Maximum rest-frame phase (in days since explosion) over which the model
    /// is valid and evaluated by the pipeline. Defaults to 100.0 days.
    fn max_phase_days(&self) -> f64 {
        100.0
    }

    /// Minimum rest-frame phase (in days since explosion) before which the model
    /// always returns inactive (`99.0`) magnitudes. Defaults to `0.0`.
    fn min_phase_days(&self) -> f64 {
        0.0
    }

    /// Maximum rest-frame phase for a specific transient type.
    /// Defaults to `self.max_phase_days()`.
    fn max_phase_days_for_type(&self, _transient_type: TransientType) -> f64 {
        self.max_phase_days()
    }

    /// Maximum rest-frame phase for a specific transient instance.
    /// Checks `instance.model_params["max_phase_days"]` first, then falls back
    /// to `self.max_phase_days_for_type(instance.transient_type)`.
    fn max_phase_days_for_instance(&self, instance: &TransientInstance) -> f64 {
        instance
            .model_params
            .get("max_phase_days")
            .copied()
            .unwrap_or_else(|| self.max_phase_days_for_type(instance.transient_type))
    }

    /// Conservative brightest (most negative) rest-frame + K-corrected absolute magnitude bound
    /// `M_min(instance)` such that `m_app(t) >= M_min(instance) + mu(d_L)` at zero dust extinction.
    ///
    /// Used by the pre-evaluation detectability gate to guarantee zero false negatives across
    /// both peak-normalized parametric templates and physics-driven models (`Fiesta*`, `MetzgerKN`,
    /// `BlastwaveModel`) whose brightness does not depend on `instance.peak_abs_mag`.
    fn peak_abs_mag_bound(&self, instance: &TransientInstance) -> f64 {
        let ceiling = match instance.transient_type {
            TransientType::Kilonova => -19.0,
            TransientType::SupernovaIa => -22.5,
            TransientType::SupernovaII
            | TransientType::SupernovaIbc
            | TransientType::SupernovaIIb
            | TransientType::SupernovaIax => -22.5,
            TransientType::Tde => -24.5,
            TransientType::Fbot => -23.5,
            TransientType::Afterglow => -38.0,
            TransientType::ShockedCocoon => -22.5,
            TransientType::CsmInteraction => -24.0,
            TransientType::Custom => -25.0,
        };
        // Rayleigh-Jeans thermal / steep blue SED K-correction ceiling (F_nu ~ nu^2 => K(z) = -7.5 log10(1 + z)),
        // strictly <= bolometric -2.5 log10(1 + z) for all z >= 0 so hot high-z blackbodies are never pruned.
        ceiling - 7.5 * (1.0 + instance.z.max(0.0)).log10()
    }

    /// Optional strict per-instance absolute magnitude lower bound (zero false negatives)
    /// used exclusively by the secondary seeded Filter 2 pass.
    fn strict_abs_mag_lower_bound(&self, _instance: &TransientInstance) -> Option<f64> {
        None
    }

    /// Batch evaluate with an optional minimum JAX/XLA padding bucket (`>= min_bucket`).
    fn batch_evaluate_with_min_bucket(
        &self,
        instances: &[&TransientInstance],
        times_mjd: &[&[f64]],
        bands_mjd: &[&[Band]],
        _min_bucket: usize,
    ) -> Vec<Result<LightcurveEvaluation>> {
        self.batch_evaluate(instances, times_mjd, bands_mjd)
    }

    /// Evaluate multiple transients in a single batch call.
    ///
    /// Default implementation falls back to sequential `evaluate()` calls.
    /// Models that support GPU batching (e.g., fiestaEM with JAX vmap) should
    /// override this for dramatically better throughput.
    fn batch_evaluate(
        &self,
        instances: &[&TransientInstance],
        times_mjd: &[&[f64]],
        bands: &[&[Band]],
    ) -> Vec<Result<LightcurveEvaluation>> {
        instances
            .iter()
            .zip(times_mjd.iter())
            .zip(bands.iter())
            .map(|((inst, t), b)| self.evaluate(inst, t, b))
            .collect()
    }
}
