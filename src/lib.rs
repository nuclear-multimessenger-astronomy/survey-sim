#![warn(missing_docs)]

//! High-performance Monte Carlo survey simulation framework for transient astronomy.
//!
//! `survey-sim` models how astronomical time-domain surveys detect and bias transient
//! populations across a 3-phase pipeline: spatial-temporal matching via [HEALPix](https://healpix.sourceforge.io/),
//! light-curve evaluation (native Rust or Python callbacks), and realistic AB-magnitude
//! detection/stacking cuts with unbinned [Horvitz-Thompson](https://doi.org/10.1080/01621459.1952.10483446)
//! sensitive spacetime volume (`<VT>`) and volumetric rate recovery.

/// Inter-visit survey cadence and return-time statistics.
pub mod cadence;
/// YAML/JSON simulation configuration schema.
pub mod config;
/// SNR detection, flux noise, exposure stacking, and zero-false-negative pre-filters.
pub mod detection;
/// N-dimensional detection efficiency grids, volumetric rates, and imposter contamination.
pub mod efficiency;
/// Telescope, detector, passband, and extinction ratio presets.
pub mod instrument;
/// Analytic, relativistic blastwave, cosmology/extinction, and Python callback light-curve models.
pub mod lightcurve;
/// Multi-threaded 3-phase Monte Carlo survey and Target-of-Opportunity pipelines.
pub mod pipeline;
/// Astrophysical transient population generators and volumetric/evolved redshift samplers.
pub mod population;
/// 2D/3D HEALPix gravitational-wave localization skymaps (BAYESTAR distance posteriors).
pub mod skymap;
/// HEALPix spatial indexing and ZTF 64-quadrant focal-plane chip-gap geometry.
pub mod spatial;
/// Survey pointing stores, instrument footprint depth queries, and survey data loaders.
pub mod survey;
/// Core astronomical coordinates, photometric bands, flat ΛCDM cosmology, and transient types.
pub mod types;

pub use config::SimulationConfig;
pub use detection::{DetectionCriteria, DetectionResult, is_potentially_detectable};
pub use instrument::InstrumentConfig;
pub use lightcurve::{LightcurveEvaluation, LightcurveModel};
pub use pipeline::{SimulationPipeline, SimulationResult};
pub use pipeline::too::{run_too_simulation, TooEventResult, TooSimulationResult};
pub use population::{PopulationGenerator, TransientPopulation};
pub use survey::observing_scenario::{GwEvent, load_observing_scenario};
pub use survey::too::{
    TooStrategy, TooTrigger, TooVisit,
    RubinGoldToo, RubinSilverToo, ZtfToo, UltrasatToo, UvexToo,
    builtin_strategy,
};
pub use skymap::Skymap;
pub use survey::{SurveyLoader, SurveyObservation, SurveyStore};
pub use types::{Band, Cosmology, SkyCoord, TransientInstance, TransientType};
