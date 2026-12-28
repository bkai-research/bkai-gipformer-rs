//! gipformer on Candle. CPU recognition: `search::Shared::load`, then one `search::Recognizer` per thread.
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod kernel;
pub mod model;
pub mod search;
