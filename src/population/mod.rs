//! Synthetic transient population generators and cosmological redshift/parameter samplers.

/// Cosmological volume-weighted redshift, isotropic sky, and host/luminosity samplers.
pub mod distributions;
/// Built-in physical and phenomenological transient population generators.
pub mod generator;
/// CSV-catalog-backed on-axis and off-axis GRB afterglow population generators.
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

    /// Optional unique label identifying this population in multi-population pipelines
    /// (e.g. `"BNS_Kilonova"` vs `"NSBH_Kilonova"` when both share `TransientType::Kilonova`).
    fn population_label(&self) -> Option<&str> {
        None
    }
}

/// A named population pairing an explicit label with its generator.
pub struct TransientPopulation {
    /// Explicit population label used to match light-curve models in multi-population pipelines.
    pub name: String,
    /// Underlying population generator instance.
    pub generator: Box<dyn PopulationGenerator>,
}

impl TransientPopulation {
    /// Wrap a `PopulationGenerator` with an explicit pipeline label `name`.
    pub fn new(name: &str, generator: Box<dyn PopulationGenerator>) -> Self {
        Self {
            name: name.to_string(),
            generator,
        }
    }
}

impl PopulationGenerator for TransientPopulation {
    fn generate(&self, n: usize, rng: &mut dyn rand::RngCore) -> Vec<TransientInstance> {
        self.generator.generate(n, rng)
    }

    fn volumetric_rate(&self) -> f64 {
        self.generator.volumetric_rate()
    }

    fn transient_type(&self) -> TransientType {
        self.generator.transient_type()
    }

    fn z_max(&self) -> f64 {
        self.generator.z_max()
    }

    fn rate_evolution(&self, z: f64) -> f64 {
        self.generator.rate_evolution(z)
    }

    fn unbinned_vt_weight(&self, z: f64, cosmo: &Cosmology) -> Option<f64> {
        self.generator.unbinned_vt_weight(z, cosmo)
    }

    fn population_label(&self) -> Option<&str> {
        Some(self.name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::population::generator::CsmInteractionPopulation;

    #[test]
    fn test_transient_population_delegates_rate_evolution_and_vt_weight() {
        let cosmo = Cosmology::default();
        let inner = CsmInteractionPopulation::new(250.0, 0.3, -17.5, 60000.0, 60365.25);
        let expected_evol = inner.rate_evolution(0.2);
        let expected_vt = inner.unbinned_vt_weight(0.2, &cosmo);
        assert!(expected_evol > 1.5);

        let wrapped = TransientPopulation::new("CSM_Evolved", Box::new(inner));
        assert_eq!(wrapped.population_label(), Some("CSM_Evolved"));
        assert!((wrapped.rate_evolution(0.2) - expected_evol).abs() < 1e-12);
        assert_eq!(wrapped.unbinned_vt_weight(0.2, &cosmo), expected_vt);
    }
}
