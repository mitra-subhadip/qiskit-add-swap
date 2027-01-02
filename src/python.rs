//! Python bindings: the `qiskit_add_swap._core` module.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

impl From<crate::Error> for PyErr {
    fn from(error: crate::Error) -> Self {
        PyValueError::new_err(error.0)
    }
}

#[pymodule]
mod _core {
    use super::*;
    use crate::{Emit, Routing};

    /// A routed instruction: `("op", index, 0)`, `("swap", p, q)` or
    /// `("bridge", index, middle)`.
    type PyStep = (&'static str, u32, u32);

    /// The crate's `Device`.
    #[pyclass(frozen)]
    struct Device(crate::Device);

    #[pymethods]
    impl Device {
        /// `edges` are `(p, q, error)`. Direction does not matter.
        #[new]
        fn new(num_qubits: usize, edges: Vec<(u32, u32, f64)>) -> PyResult<Self> {
            Ok(Self(crate::Device::new(num_qubits, &edges)?))
        }

        #[getter]
        fn num_qubits(&self) -> usize {
            self.0.num_qubits()
        }

        /// True when the device has no error data to act on, so every edge
        /// costs the same.
        #[getter]
        fn uniform(&self) -> bool {
            self.0.is_uniform()
        }
    }

    /// The crate's `Circuit`.
    #[pyclass(frozen)]
    struct Circuit(crate::Circuit);

    #[pymethods]
    impl Circuit {
        /// `units` are `(qubit, qubit, number of two-qubit gates, bridgeable)`.
        /// `op_preds[i]` lists the earlier operations that operation `i` must
        /// follow, and `op_unit[i]` is the unit it belongs to, if any.
        #[new]
        fn new(
            num_qubits: usize,
            units: Vec<(u32, u32, u32, bool)>,
            op_preds: Vec<Vec<u32>>,
            op_unit: Vec<Option<u32>>,
        ) -> PyResult<Self> {
            let units = units
                .into_iter()
                .map(|(a, b, gates, bridge)| crate::TwoQubitUnit {
                    qubits: [a, b],
                    gates,
                    bridge,
                })
                .collect();
            Ok(Self(crate::Circuit::new(
                num_qubits, units, op_preds, op_unit,
            )?))
        }
    }

    /// The crate's `Config`.
    #[pyclass(frozen)]
    struct Config(crate::Config);

    #[pymethods]
    impl Config {
        /// Takes any field of [`crate::Config`] as a keyword. `None` leaves the
        /// default in place, so Python callers can pass their own optional
        /// arguments straight through.
        #[new]
        #[pyo3(signature = (**settings))]
        fn new(settings: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            let mut config = crate::Config::default();
            macro_rules! set {
                ($name:ident, $value:ident: $($field:ident)*) => {
                    match $name.as_str() {
                        $(stringify!($field) => if !$value.is_none() { config.$field = $value.extract()? },)*
                        other => return Err(PyTypeError::new_err(format!("unknown setting {other:?}"))),
                    }
                };
            }
            for (name, value) in settings.into_iter().flatten() {
                let name: String = name.extract()?;
                set!(name, value: width children tolerance head lookahead_share lookahead_weight lookahead_decay
                    stall_limit depth_weight max_paths trials noise seed layout_iterations layout_finalists splits
                    swap_back merge);
            }
            Ok(Self(config))
        }
    }

    /// What Python gets back for one routing: the instructions, where each
    /// logical qubit ends up, the objective and the depth.
    type PyRouting = (Vec<PyStep>, Vec<u32>, f64, f64);

    fn to_py(circuit: &crate::Circuit, routing: crate::Routing) -> PyRouting {
        (
            emit(circuit, &routing),
            routing.final_layout,
            routing.objective,
            routing.depth,
        )
    }

    /// All routing attempts from `layout`, best first. Give `trials` to run
    /// only the attempts with those numbers (see `attempts_in` in the crate).
    #[pyfunction]
    #[pyo3(signature = (device, circuit, layout, config, trials=None))]
    fn attempts(
        py: Python<'_>,
        device: &Device,
        circuit: &Circuit,
        layout: Vec<u32>,
        config: &Config,
        trials: Option<Vec<usize>>,
    ) -> PyResult<Vec<PyRouting>> {
        let (device, circuit, config) = (&device.0, &circuit.0, &config.0);
        let routings = py.detach(|| match &trials {
            Some(trials) => crate::attempts_in(device, circuit, &layout, config, trials),
            None => crate::attempts(device, circuit, &layout, config),
        })?;
        Ok(routings.into_iter().map(|r| to_py(circuit, r)).collect())
    }

    /// The attempts worth running on the error-free copy of a device, because
    /// the noisy device does not make them already (see `fresh_on_uniform` in
    /// the crate).
    #[pyfunction]
    fn fresh_on_uniform(config: &Config) -> Vec<usize> {
        crate::fresh_on_uniform(&config.0)
    }

    /// Routes the two halves of the circuit separately (see `halved` in the
    /// crate). `None` if the circuit was not cut.
    #[pyfunction]
    fn halved(
        py: Python<'_>,
        device: &Device,
        circuit: &Circuit,
        layout: Vec<u32>,
        config: &Config,
    ) -> PyResult<Option<PyRouting>> {
        let (device, circuit, config) = (&device.0, &circuit.0, &config.0);
        let routing = py.detach(|| crate::halved(device, circuit, &layout, config))?;
        Ok(routing.map(|r| to_py(circuit, r)))
    }

    /// A layout and a routing that starts from it: instructions, objective and
    /// depth.
    type PyRefined = (Vec<u32>, Vec<PyStep>, f64, f64);

    /// Runs the layout searches (see `refine_layout` in the crate). For each
    /// one it returns the best layout found and, when an anchor is given, a
    /// second answer chosen from the placements only.
    #[pyfunction]
    fn refine_layout(
        py: Python<'_>,
        device: &Device,
        circuit: &Circuit,
        searches: Vec<Vec<Vec<u32>>>,
        anchor: Vec<Option<u32>>,
        config: &Config,
    ) -> PyResult<Vec<(PyRefined, Option<PyRefined>)>> {
        let (device, circuit, config) = (&device.0, &circuit.0, &config.0);
        let settled =
            py.detach(|| crate::refine_layout(device, circuit, &searches, &anchor, config))?;
        let to_py = |(layout, routing): crate::Refined| {
            let steps = emit(circuit, &routing);
            (layout, steps, routing.objective, routing.depth)
        };
        let both = |(found, pinned): (crate::Refined, Option<crate::Refined>)| {
            (to_py(found), pinned.map(to_py))
        };
        Ok(settled.into_iter().map(both).collect())
    }

    /// The routed instructions in order (see `PyStep`).
    fn emit(circuit: &crate::Circuit, routing: &Routing) -> Vec<PyStep> {
        crate::schedule(circuit, &routing.steps)
            .into_iter()
            .map(|emit| match emit {
                Emit::Op(op) => ("op", op, 0),
                Emit::Swap(p, q) => ("swap", p, q),
                Emit::Bridge(op, middle) => ("bridge", op, middle),
            })
            .collect()
    }
}
