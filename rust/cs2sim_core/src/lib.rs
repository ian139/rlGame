//! Batched headless CS2-style simulator core. Pure-Rust logic lives in the modules below;
//! `py` holds the PyO3 bindings (feature `python`).

pub mod bomb;
pub mod combat;
pub mod env;
pub mod math;
pub mod movement;
pub mod nav;
pub mod rng;
pub mod script;
pub mod world;

#[cfg(feature = "python")]
mod py;
