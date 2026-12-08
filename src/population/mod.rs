pub mod distributions;
pub mod generator;
pub mod grb;

use crate::types::{Cosmology, TransientInstance, TransientType};

/// Trait for generating transient populations.
pub trait PopulationGenerator: Send + Sync {
    /// Generate n transient instances using the provided RNG.
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance>;

    /// Volumetric rate in Gpc^-3 yr^-1.
    fn volumetric_rate(&self) -> f64;

    /// Transient type for this population.
    fn transient_type(&self) -> TransientType;

    /// Configured upper redshift bound `z_max` of the simulated volume.
    fn z_max(&self) -> f64 {
        0.5
    }

    /// Dimensionless comoving volumetric rate evolution factor `R(z) / R(0)`
    /// (e.g. Hopkins & Beacom 2006 / Madau & Dickinson 2014 cosmic star-formation history,
    /// or Karmen et al. 2026 TDE galaxy/BHMF/obscuration evolution). Defaults to `1.0`.
    fn rate_evolution(&self, _z: f64) -> f64 {
        1.0
    }

    /// Per-detection Horvitz-Thompson comoving volume weight (Gpc^3) for unbinned `<VT>`
    /// estimation (`<VT> = T / N_sim * sum_{det} w_i`).
    ///
    /// For standard volumetric populations drawing `z ~ p(z) = (dV/dz) / V(z_max)`,
    /// `w_i = V(z_max) * [R(z_i) / R(0)] / (1 + z_i)` (Horvitz & Thompson 1952; Tiwari 2018).
    /// Returns `None` for empirical catalog-sampled populations without an analytical `p(z)`.
    fn unbinned_vt_weight(&self, z: f64, cosmo: &Cosmology) -> Option<f64> {
        let z_pos = z.max(0.0);
        Some(cosmo.comoving_volume(self.z_max()) * self.rate_evolution(z_pos) / (1.0 + z_pos))
    }
}

/// A named population with its generator.
pub struct TransientPopulation {
    pub name: String,
    pub generator: Box<dyn PopulationGenerator>,
}

impl TransientPopulation {
    pub fn new(name: &str, generator: Box<dyn PopulationGenerator>) -> Self {
        Self {
            name: name.to_string(),
            generator,
        }
    }
}
