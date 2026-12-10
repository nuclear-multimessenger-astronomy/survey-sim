use pyo3::prelude::*;

mod py_survey;
mod py_population;
mod py_lightcurve;
mod py_detection;
mod py_pipeline;
mod py_rates;
mod py_skymap;

/// Compiled Rust core extension powering ``survey_sim`` via PyO3.
///
/// Releases CPython's Global Interpreter Lock (GIL, https://docs.python.org/3/glossary.html#term-global-interpreter-lock)
/// during multi-threaded HEALPix matching, photometry noise simulation, and rate integration.
#[pymodule]
fn survey_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    py_survey::register(m)?;
    py_population::register(m)?;
    py_lightcurve::register(m)?;
    py_detection::register(m)?;
    py_pipeline::register(m)?;
    py_rates::register(m)?;
    py_skymap::register(m)?;
    Ok(())
}
