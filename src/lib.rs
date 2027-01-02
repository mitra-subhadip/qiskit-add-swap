//! A SWAP router for quantum circuits.
//!
//! The pieces, in the order you would use them: a [`Device`] describes the QPU coupling graph,
//! [`Circuit`] is the Quantum circuit DAG, [`route`] decides where the SWAPs go, and
//! [`schedule()`] turns that answer back into a full list of the original operations.

mod circuit;
mod device;
#[cfg(feature = "python")]
mod python;
mod router;
mod schedule;
mod search;

pub use circuit::{Circuit, TwoQubitUnit};
pub use device::Device;
pub use router::{
    Config, Refined, Routing, Step, attempts, attempts_in, fresh_on_uniform, halved, refine_layout,
    route,
};
pub use schedule::{Emit, schedule};

/// Error for incorrect input circuits which can be routed.
#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}
