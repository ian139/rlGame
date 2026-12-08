//! Batched headless CS2-style simulator core. Pure-Rust logic lives in the modules below;
//! `py` holds the PyO3 bindings (feature `python`).

pub mod combat;
pub mod math;
pub mod movement;
pub mod rng;
pub mod world;

#[cfg(feature = "python")]
mod py {
    use pyo3::prelude::*;

    #[pyfunction]
    fn core_version() -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    #[pymodule]
    fn cs2rl_sim_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(core_version, m)?)?;
        Ok(())
    }
}
