use std::sync::Arc;

use pyo3::prelude::*;

use survey_sim::population::generator::*;
use survey_sim::population::grb::{GrbCatalog, GrbPopulation, OnAxisGrbPopulation, OffAxisGrbPopulation};

/// Python wrapper for KilonovaPopulation.
#[pyclass]
#[pyo3(name = "KilonovaPopulation")]
pub struct PyKilonovaPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
    pub(crate) host_av_mean: f64,
    pub(crate) host_av_std: f64,
    pub(crate) host_av_max: f64,
}

#[pymethods]
impl PyKilonovaPopulation {
    #[new]
    #[pyo3(signature = (rate=1000.0, z_max=0.3, peak_abs_mag=-16.0, host_av_mean=0.05, host_av_std=0.15, host_av_max=1.5))]
    fn new(
        rate: f64,
        z_max: f64,
        peak_abs_mag: f64,
        host_av_mean: f64,
        host_av_std: f64,
        host_av_max: f64,
    ) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            host_av_mean,
            host_av_std,
            host_av_max,
        }
    }
}

impl PyKilonovaPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> KilonovaPopulation {
        KilonovaPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
            .with_host_extinction(self.host_av_mean, self.host_av_std, self.host_av_max)
    }
}

/// Python wrapper for FixedMetzgerKilonovaPopulation.
#[pyclass]
#[pyo3(name = "FixedMetzgerKilonovaPopulation")]
pub struct PyFixedMetzgerKilonovaPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) mej: f64,
    pub(crate) vej: f64,
    pub(crate) kappa: f64,
    pub(crate) host_av_mean: f64,
    pub(crate) host_av_std: f64,
    pub(crate) host_av_max: f64,
}

#[pymethods]
impl PyFixedMetzgerKilonovaPopulation {
    #[new]
    #[pyo3(signature = (mej, vej, kappa, rate=1000.0, z_max=0.3, host_av_mean=0.05, host_av_std=0.15, host_av_max=1.5))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mej: f64,
        vej: f64,
        kappa: f64,
        rate: f64,
        z_max: f64,
        host_av_mean: f64,
        host_av_std: f64,
        host_av_max: f64,
    ) -> Self {
        Self {
            rate,
            z_max,
            mej,
            vej,
            kappa,
            host_av_mean,
            host_av_std,
            host_av_max,
        }
    }
}

impl PyFixedMetzgerKilonovaPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> FixedMetzgerKilonovaPopulation {
        FixedMetzgerKilonovaPopulation::new(
            self.rate, self.z_max, mjd_min, mjd_max,
            self.mej, self.vej, self.kappa,
        )
        .with_host_extinction(self.host_av_mean, self.host_av_std, self.host_av_max)
    }
}

/// Python wrapper for Bu2026KilonovaPopulation.
#[pyclass]
#[pyo3(name = "Bu2026KilonovaPopulation")]
pub struct PyBu2026KilonovaPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) host_av_mean: f64,
    pub(crate) host_av_std: f64,
    pub(crate) host_av_max: f64,
}

#[pymethods]
impl PyBu2026KilonovaPopulation {
    #[new]
    #[pyo3(signature = (rate=1000.0, z_max=0.3, host_av_mean=0.05, host_av_std=0.15, host_av_max=1.5))]
    fn new(
        rate: f64,
        z_max: f64,
        host_av_mean: f64,
        host_av_std: f64,
        host_av_max: f64,
    ) -> Self {
        Self {
            rate,
            z_max,
            host_av_mean,
            host_av_std,
            host_av_max,
        }
    }
}

impl PyBu2026KilonovaPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> Bu2026KilonovaPopulation {
        Bu2026KilonovaPopulation::new(self.rate, self.z_max, mjd_min, mjd_max)
            .with_host_extinction(self.host_av_mean, self.host_av_std, self.host_av_max)
    }
}

/// Python wrapper for FixedBu2026KilonovaPopulation.
#[pyclass]
#[pyo3(name = "FixedBu2026KilonovaPopulation")]
pub struct PyFixedBu2026KilonovaPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) log10_mej_dyn: f64,
    pub(crate) v_ej_dyn: f64,
    pub(crate) ye_dyn: f64,
    pub(crate) log10_mej_wind: f64,
    pub(crate) v_ej_wind: f64,
    pub(crate) ye_wind: f64,
    pub(crate) inclination_em: f64,
    pub(crate) vary_inclination: bool,
    pub(crate) host_av_mean: f64,
    pub(crate) host_av_std: f64,
    pub(crate) host_av_max: f64,
}

#[pymethods]
impl PyFixedBu2026KilonovaPopulation {
    #[new]
    #[pyo3(signature = (
        log10_mej_dyn, v_ej_dyn, ye_dyn,
        log10_mej_wind, v_ej_wind, ye_wind,
        inclination_em=0.0,
        rate=1000.0, z_max=0.3,
        vary_inclination=false,
        host_av_mean=0.05, host_av_std=0.15, host_av_max=1.5,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        log10_mej_dyn: f64, v_ej_dyn: f64, ye_dyn: f64,
        log10_mej_wind: f64, v_ej_wind: f64, ye_wind: f64,
        inclination_em: f64,
        rate: f64, z_max: f64,
        vary_inclination: bool,
        host_av_mean: f64, host_av_std: f64, host_av_max: f64,
    ) -> Self {
        Self {
            rate, z_max,
            log10_mej_dyn, v_ej_dyn, ye_dyn,
            log10_mej_wind, v_ej_wind, ye_wind,
            inclination_em,
            vary_inclination,
            host_av_mean, host_av_std, host_av_max,
        }
    }
}

impl PyFixedBu2026KilonovaPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> FixedBu2026KilonovaPopulation {
        let mut pop = FixedBu2026KilonovaPopulation::new(
            self.rate, self.z_max, mjd_min, mjd_max,
            self.log10_mej_dyn, self.v_ej_dyn, self.ye_dyn,
            self.log10_mej_wind, self.v_ej_wind, self.ye_wind,
            self.inclination_em,
        )
        .with_host_extinction(self.host_av_mean, self.host_av_std, self.host_av_max);
        pop.vary_inclination = self.vary_inclination;
        pop
    }
}

/// Python wrapper for SupernovaIaPopulation.
#[pyclass]
#[pyo3(name = "SupernovaIaPopulation")]
pub struct PySupernovaIaPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
}

#[pymethods]
impl PySupernovaIaPopulation {
    #[new]
    #[pyo3(signature = (rate=30000.0, z_max=1.0, peak_abs_mag=-19.3))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
        }
    }
}

impl PySupernovaIaPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> SupernovaIaPopulation {
        SupernovaIaPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
    }
}

/// Python wrapper for SupernovaIIPopulation.
#[pyclass]
#[pyo3(name = "SupernovaIIPopulation")]
pub struct PySupernovaIIPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
}

#[pymethods]
impl PySupernovaIIPopulation {
    #[new]
    #[pyo3(signature = (rate=70000.0, z_max=0.5, peak_abs_mag=-17.0))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
        }
    }
}

impl PySupernovaIIPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> SupernovaIIPopulation {
        SupernovaIIPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
    }
}

/// Python wrapper for SupernovaIbcPopulation.
#[pyclass]
#[pyo3(name = "SupernovaIbcPopulation")]
pub struct PySupernovaIbcPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
}

#[pymethods]
impl PySupernovaIbcPopulation {
    #[new]
    #[pyo3(signature = (rate=25000.0, z_max=0.3, peak_abs_mag=-17.5))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
        }
    }
}

impl PySupernovaIbcPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> SupernovaIbcPopulation {
        SupernovaIbcPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
    }
}

/// Python wrapper for AfterglowPopulation.
#[pyclass]
#[pyo3(name = "AfterglowPopulation")]
pub struct PyAfterglowPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
}

#[pymethods]
impl PyAfterglowPopulation {
    #[new]
    #[pyo3(signature = (rate=1.0, z_max=1.0, peak_abs_mag=-22.0))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
        }
    }
}

impl PyAfterglowPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> AfterglowPopulation {
        AfterglowPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
    }
}

/// Python wrapper for SupernovaIIbPopulation.
#[pyclass]
#[pyo3(name = "SupernovaIIbPopulation")]
pub struct PySupernovaIIbPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
}

#[pymethods]
impl PySupernovaIIbPopulation {
    #[new]
    #[pyo3(signature = (rate=1200.0, z_max=0.15, peak_abs_mag=-16.5))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
        }
    }
}

impl PySupernovaIIbPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> SupernovaIIbPopulation {
        SupernovaIIbPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
    }
}

/// Python wrapper for ShockedCocoonPopulation.
#[pyclass]
#[pyo3(name = "ShockedCocoonPopulation")]
pub struct PyShockedCocoonPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
}

#[pymethods]
impl PyShockedCocoonPopulation {
    #[new]
    #[pyo3(signature = (rate=30.0, z_max=0.30, peak_abs_mag=-16.0))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
        }
    }
}

impl PyShockedCocoonPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> survey_sim::population::generator::ShockedCocoonPopulation {
        survey_sim::population::generator::ShockedCocoonPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
    }
}

/// Python wrapper for SupernovaIaxPopulation.
#[pyclass]
#[pyo3(name = "SupernovaIaxPopulation")]
pub struct PySupernovaIaxPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
}

#[pymethods]
impl PySupernovaIaxPopulation {
    #[new]
    #[pyo3(signature = (rate=3000.0, z_max=0.20, peak_abs_mag=-15.0))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
        }
    }
}

impl PySupernovaIaxPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> survey_sim::population::generator::SupernovaIaxPopulation {
        survey_sim::population::generator::SupernovaIaxPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
    }
}

/// Python wrapper for CsmInteractionPopulation.
#[pyclass]
#[pyo3(name = "CsmInteractionPopulation")]
pub struct PyCsmInteractionPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
    pub(crate) use_rate_evolution: bool,
}

#[pymethods]
impl PyCsmInteractionPopulation {
    #[new]
    #[pyo3(signature = (rate=250.0, z_max=0.25, peak_abs_mag=-17.5, use_rate_evolution=true))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64, use_rate_evolution: bool) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            use_rate_evolution,
        }
    }
}

impl PyCsmInteractionPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> survey_sim::population::generator::CsmInteractionPopulation {
        survey_sim::population::generator::CsmInteractionPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
            .with_rate_evolution(self.use_rate_evolution)
    }
}

/// Python wrapper for TdePopulation.
#[pyclass]
#[pyo3(name = "TdePopulation")]
pub struct PyTdePopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
    pub(crate) use_luminosity_function: bool,
    pub(crate) use_rate_evolution: bool,
    pub(crate) bhmf_model: String,
}

#[pymethods]
impl PyTdePopulation {
    #[new]
    #[pyo3(signature = (rate=100.0, z_max=0.5, peak_abs_mag=-20.0,
                         use_luminosity_function=false, use_rate_evolution=false,
                         bhmf_model="illustris"))]
    fn new(
        rate: f64,
        z_max: f64,
        peak_abs_mag: f64,
        use_luminosity_function: bool,
        use_rate_evolution: bool,
        bhmf_model: &str,
    ) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
            use_luminosity_function,
            use_rate_evolution,
            bhmf_model: bhmf_model.to_string(),
        }
    }
}

impl PyTdePopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> TdePopulation {
        if self.use_luminosity_function && self.use_rate_evolution {
            let bhmf = match self.bhmf_model.as_str() {
                "shankar" => survey_sim::efficiency::tde::BhmfModel::Shankar,
                _ => survey_sim::efficiency::tde::BhmfModel::Illustris,
            };
            TdePopulation::from_luminosity_function_evolved(self.z_max, bhmf, mjd_min, mjd_max)
        } else if self.use_luminosity_function {
            TdePopulation::from_luminosity_function(self.z_max, mjd_min, mjd_max)
        } else {
            TdePopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
        }
    }
}

/// Python wrapper for FbotPopulation.
#[pyclass]
#[pyo3(name = "FbotPopulation")]
pub struct PyFbotPopulation {
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) peak_abs_mag: f64,
}

#[pymethods]
impl PyFbotPopulation {
    #[new]
    #[pyo3(signature = (rate=65.0, z_max=0.3, peak_abs_mag=-18.7))]
    fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
        Self {
            rate,
            z_max,
            peak_abs_mag,
        }
    }
}

impl PyFbotPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> FbotPopulation {
        FbotPopulation::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
    }
}

/// Python wrapper for GrbPopulation (blastwave afterglow from CSV catalog).
#[pyclass]
#[pyo3(name = "GrbPopulation")]
pub struct PyGrbPopulation {
    pub(crate) csv_path: String,
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
}

#[pymethods]
impl PyGrbPopulation {
    #[new]
    #[pyo3(signature = (csv_path, rate=1.0, z_max=6.0))]
    fn new(csv_path: &str, rate: f64, z_max: f64) -> Self {
        Self {
            csv_path: csv_path.to_string(),
            rate,
            z_max,
        }
    }
}

impl PyGrbPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> PyResult<GrbPopulation> {
        let catalog = GrbCatalog::from_csv(&self.csv_path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(GrbPopulation::new(
            Arc::new(catalog),
            self.rate,
            self.z_max,
            mjd_min,
            mjd_max,
        ))
    }
}

/// Python wrapper for OnAxisGrbPopulation (on-axis afterglows from CSV catalog).
#[pyclass]
#[pyo3(name = "OnAxisGrbPopulation")]
pub struct PyOnAxisGrbPopulation {
    pub(crate) csv_path: String,
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
    pub(crate) fixed_coord: Option<(f64, f64)>,
}

#[pymethods]
impl PyOnAxisGrbPopulation {
    #[new]
    #[pyo3(signature = (csv_path, rate=1.3, z_max=6.0, fixed_coord=None))]
    fn new(csv_path: &str, rate: f64, z_max: f64, fixed_coord: Option<(f64, f64)>) -> Self {
        Self {
            csv_path: csv_path.to_string(),
            rate,
            z_max,
            fixed_coord,
        }
    }
}

impl PyOnAxisGrbPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> PyResult<OnAxisGrbPopulation> {
        let catalog = GrbCatalog::from_csv(&self.csv_path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let mut pop = OnAxisGrbPopulation::new(
            Arc::new(catalog),
            self.rate,
            self.z_max,
            mjd_min,
            mjd_max,
        );
        if let Some((ra, dec)) = self.fixed_coord {
            pop = pop.with_fixed_coord(ra, dec);
        }
        Ok(pop)
    }
}

/// Python wrapper for OffAxisGrbPopulation (off-axis/orphan afterglows with volumetric z).
#[pyclass]
#[pyo3(name = "OffAxisGrbPopulation")]
pub struct PyOffAxisGrbPopulation {
    pub(crate) csv_path: String,
    pub(crate) rate: f64,
    pub(crate) z_max: f64,
}

#[pymethods]
impl PyOffAxisGrbPopulation {
    #[new]
    #[pyo3(signature = (csv_path, rate=800.0, z_max=1.0))]
    fn new(csv_path: &str, rate: f64, z_max: f64) -> Self {
        Self {
            csv_path: csv_path.to_string(),
            rate,
            z_max,
        }
    }
}

impl PyOffAxisGrbPopulation {
    pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> PyResult<OffAxisGrbPopulation> {
        let catalog = GrbCatalog::from_csv(&self.csv_path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(OffAxisGrbPopulation::new(
            Arc::new(catalog),
            self.rate,
            self.z_max,
            mjd_min,
            mjd_max,
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyKilonovaPopulation>()?;
    m.add_class::<PyFixedMetzgerKilonovaPopulation>()?;
    m.add_class::<PyBu2026KilonovaPopulation>()?;
    m.add_class::<PyFixedBu2026KilonovaPopulation>()?;
    m.add_class::<PySupernovaIaPopulation>()?;
    m.add_class::<PySupernovaIIPopulation>()?;
    m.add_class::<PySupernovaIbcPopulation>()?;
    m.add_class::<PySupernovaIIbPopulation>()?;
    m.add_class::<PySupernovaIaxPopulation>()?;
    m.add_class::<PyCsmInteractionPopulation>()?;
    m.add_class::<PyShockedCocoonPopulation>()?;
    m.add_class::<PyTdePopulation>()?;
    m.add_class::<PyFbotPopulation>()?;
    m.add_class::<PyAfterglowPopulation>()?;
    m.add_class::<PyGrbPopulation>()?;
    m.add_class::<PyOnAxisGrbPopulation>()?;
    m.add_class::<PyOffAxisGrbPopulation>()?;
    Ok(())
}
