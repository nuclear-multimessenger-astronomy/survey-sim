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
    #[pyo3(signature = (rate=1000.0, z_max=0.3, peak_abs_mag=-16.0, host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0))]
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
    #[pyo3(signature = (mej, vej, kappa, rate=1000.0, z_max=0.3, host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0))]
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
    #[pyo3(signature = (rate=1000.0, z_max=0.3, host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0))]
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
        host_av_mean=0.0, host_av_std=0.0, host_av_max=0.0,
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

/// Define a PyO3 wrapper around a Rust population taking `(rate, z_max, peak_abs_mag)`.
macro_rules! py_peak_mag_population {
    ($py_struct:ident, $py_name:literal, $rust_struct:path, $rate_def:expr, $z_def:expr, $mag_def:expr, $doc:literal) => {
        #[doc = $doc]
        #[pyclass]
        #[pyo3(name = $py_name)]
        pub struct $py_struct {
            pub(crate) rate: f64,
            pub(crate) z_max: f64,
            pub(crate) peak_abs_mag: f64,
        }

        #[pymethods]
        impl $py_struct {
            #[new]
            #[pyo3(signature = (rate=$rate_def, z_max=$z_def, peak_abs_mag=$mag_def))]
            fn new(rate: f64, z_max: f64, peak_abs_mag: f64) -> Self {
                Self { rate, z_max, peak_abs_mag }
            }
        }

        impl $py_struct {
            pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> $rust_struct {
                <$rust_struct>::new(self.rate, self.z_max, self.peak_abs_mag, mjd_min, mjd_max)
            }
        }
    };
}

py_peak_mag_population!(PySupernovaIaPopulation, "SupernovaIaPopulation", SupernovaIaPopulation, 30000.0, 1.0, -19.3, "Python wrapper for SupernovaIaPopulation.");
py_peak_mag_population!(PySupernovaIIPopulation, "SupernovaIIPopulation", SupernovaIIPopulation, 70000.0, 0.5, -17.0, "Python wrapper for SupernovaIIPopulation.");
py_peak_mag_population!(PySupernovaIbcPopulation, "SupernovaIbcPopulation", SupernovaIbcPopulation, 25000.0, 0.3, -17.5, "Python wrapper for SupernovaIbcPopulation.");
py_peak_mag_population!(PyAfterglowPopulation, "AfterglowPopulation", AfterglowPopulation, 1.0, 1.0, -22.0, "Python wrapper for AfterglowPopulation.");
py_peak_mag_population!(PySupernovaIIbPopulation, "SupernovaIIbPopulation", SupernovaIIbPopulation, 1200.0, 0.15, -16.5, "Python wrapper for SupernovaIIbPopulation.");
py_peak_mag_population!(PyShockedCocoonPopulation, "ShockedCocoonPopulation", ShockedCocoonPopulation, 30.0, 0.30, -16.0, "Python wrapper for ShockedCocoonPopulation.");
py_peak_mag_population!(PySupernovaIaxPopulation, "SupernovaIaxPopulation", SupernovaIaxPopulation, 3000.0, 0.20, -15.0, "Python wrapper for SupernovaIaxPopulation.");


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

py_peak_mag_population!(PyFbotPopulation, "FbotPopulation", FbotPopulation, 65.0, 0.3, -18.7, "Python wrapper for FbotPopulation.");

macro_rules! py_grb_csv_population {
    ($py_name:ident, $cls_str:literal, $rust_ty:ty, $rate_def:expr, $z_def:expr, $doc:literal) => {
        #[doc = $doc]
        #[pyclass]
        #[pyo3(name = $cls_str)]
        pub struct $py_name {
            pub(crate) csv_path: String,
            pub(crate) rate: f64,
            pub(crate) z_max: f64,
        }

        #[pymethods]
        impl $py_name {
            #[new]
            #[pyo3(signature = (csv_path, rate=$rate_def, z_max=$z_def))]
            fn new(csv_path: &str, rate: f64, z_max: f64) -> Self {
                Self {
                    csv_path: csv_path.to_string(),
                    rate,
                    z_max,
                }
            }
        }

        impl $py_name {
            pub fn to_generator(&self, mjd_min: f64, mjd_max: f64) -> PyResult<$rust_ty> {
                let catalog = GrbCatalog::from_csv(&self.csv_path)
                    .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
                Ok(<$rust_ty>::new(
                    Arc::new(catalog),
                    self.rate,
                    self.z_max,
                    mjd_min,
                    mjd_max,
                ))
            }
        }
    };
}

py_grb_csv_population!(
    PyGrbPopulation,
    "GrbPopulation",
    GrbPopulation,
    1.0,
    6.0,
    "Python wrapper for GrbPopulation (blastwave afterglow from CSV catalog)."
);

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

py_grb_csv_population!(
    PyOffAxisGrbPopulation,
    "OffAxisGrbPopulation",
    OffAxisGrbPopulation,
    800.0,
    1.0,
    "Python wrapper for OffAxisGrbPopulation (off-axis/orphan afterglows with volumetric z)."
);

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
