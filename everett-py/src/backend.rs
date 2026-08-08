//! Backend bindings: `StateVectorBackend`, `DensityMatrixBackend`,
//! `StabilizerBackend`, and their execution results.
//!
//! Each backend is a namespace of static methods, mirroring the Rust API where
//! these types are never constructed directly, only used via `run`/`run_*`
//! associated functions.

use pyo3::prelude::*;

use crate::circuit::PyCircuit;
use crate::convert::to_py_err;
use crate::density::PyDensityMatrix;
use crate::noise::PyNoiseModel;
use crate::state::PyState;

// --- statevector -------------------------------------------------------------

/// The result of running a circuit on [`PyStateVectorBackend`]: the final
/// state and classical register.
#[pyclass(
    name = "Execution",
    module = "everett_quantum",
    frozen,
    skip_from_py_object
)]
pub struct PyExecution(pub(crate) everett::Execution);

#[pymethods]
impl PyExecution {
    #[getter]
    fn state(&self) -> PyState {
        PyState(self.0.state().clone())
    }

    #[getter]
    fn classical(&self) -> Vec<bool> {
        self.0.classical().to_vec()
    }

    fn __repr__(&self) -> String {
        format!(
            "Execution(num_qubits={}, classical={:?})",
            self.0.state().num_qubits(),
            self.0.classical()
        )
    }
}

/// Simulates a circuit by evolving a dense statevector of `2^n` amplitudes.
#[pyclass(name = "StateVectorBackend", module = "everett_quantum")]
pub struct PyStateVectorBackend;

#[pymethods]
impl PyStateVectorBackend {
    /// Runs `circuit` from the all-zeros state with a default RNG seed.
    #[staticmethod]
    fn run(circuit: &PyCircuit) -> PyResult<PyExecution> {
        everett::StateVectorBackend::run(&circuit.0)
            .map(PyExecution)
            .map_err(to_py_err)
    }

    /// Runs `circuit` from the all-zeros state with the given RNG seed.
    #[staticmethod]
    fn run_seeded(circuit: &PyCircuit, seed: u64) -> PyResult<PyExecution> {
        everett::StateVectorBackend::run_seeded(&circuit.0, seed)
            .map(PyExecution)
            .map_err(to_py_err)
    }
}

// --- density matrix ------------------------------------------------------------

/// The result of running a circuit on [`PyDensityMatrixBackend`].
#[pyclass(
    name = "DensityMatrixExecution",
    module = "everett_quantum",
    frozen,
    skip_from_py_object
)]
pub struct PyDensityMatrixExecution(pub(crate) everett::DensityMatrixExecution);

#[pymethods]
impl PyDensityMatrixExecution {
    #[getter]
    fn density_matrix(&self) -> PyDensityMatrix {
        PyDensityMatrix(self.0.density_matrix().clone())
    }

    #[getter]
    fn classical(&self) -> Vec<bool> {
        self.0.classical().to_vec()
    }

    fn __repr__(&self) -> String {
        format!(
            "DensityMatrixExecution(num_qubits={}, classical={:?})",
            self.0.density_matrix().num_qubits(),
            self.0.classical()
        )
    }
}

/// Simulates a circuit as a density matrix, optionally with noise.
#[pyclass(name = "DensityMatrixBackend", module = "everett_quantum")]
pub struct PyDensityMatrixBackend;

#[pymethods]
impl PyDensityMatrixBackend {
    /// Runs `circuit` ideally (no noise, default seed).
    #[staticmethod]
    fn run(circuit: &PyCircuit) -> PyResult<PyDensityMatrixExecution> {
        everett::DensityMatrixBackend::run(&circuit.0)
            .map(PyDensityMatrixExecution)
            .map_err(to_py_err)
    }

    /// Runs `circuit` with the given noise model and a default seed.
    #[staticmethod]
    fn run_with_noise(
        circuit: &PyCircuit,
        noise: &PyNoiseModel,
    ) -> PyResult<PyDensityMatrixExecution> {
        everett::DensityMatrixBackend::run_with_noise(&circuit.0, &noise.0)
            .map(PyDensityMatrixExecution)
            .map_err(to_py_err)
    }

    /// Runs `circuit` with the given noise model and explicit RNG seed.
    #[staticmethod]
    fn run_with_noise_seeded(
        circuit: &PyCircuit,
        noise: &PyNoiseModel,
        seed: u64,
    ) -> PyResult<PyDensityMatrixExecution> {
        everett::DensityMatrixBackend::run_with_noise_seeded(&circuit.0, &noise.0, seed)
            .map(PyDensityMatrixExecution)
            .map_err(to_py_err)
    }
}

// --- stabilizer ----------------------------------------------------------------

/// A Pauli operator on `n` qubits, with an overall `+1`/`-1` sign.
#[pyclass(
    name = "PauliString",
    module = "everett_quantum",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyPauliString(pub(crate) everett::PauliString);

#[pymethods]
impl PyPauliString {
    fn num_qubits(&self) -> usize {
        self.0.num_qubits()
    }

    fn is_negative(&self) -> bool {
        self.0.is_negative()
    }

    /// The single-qubit Pauli on qubit `q`, one of `'I'`, `'X'`, `'Y'`, `'Z'`.
    fn pauli(&self, q: usize) -> char {
        self.0.pauli(q)
    }

    /// The expectation value `<psi|P|psi>` of this operator on `state`.
    fn expectation(&self, state: &PyState) -> f64 {
        self.0.expectation(&state.0)
    }

    fn __repr__(&self) -> String {
        format!("PauliString({})", self.0)
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

/// The result of running a Clifford circuit on [`PyStabilizerBackend`].
#[pyclass(
    name = "StabilizerExecution",
    module = "everett_quantum",
    frozen,
    skip_from_py_object
)]
pub struct PyStabilizerExecution(pub(crate) everett::StabilizerExecution);

#[pymethods]
impl PyStabilizerExecution {
    /// The `n` generators of the final state's stabilizer group.
    #[getter]
    fn generators(&self) -> Vec<PyPauliString> {
        self.0
            .generators()
            .iter()
            .cloned()
            .map(PyPauliString)
            .collect()
    }

    #[getter]
    fn classical(&self) -> Vec<bool> {
        self.0.classical().to_vec()
    }

    fn __repr__(&self) -> String {
        format!(
            "StabilizerExecution(num_generators={}, classical={:?})",
            self.0.generators().len(),
            self.0.classical()
        )
    }
}

/// Simulates a Clifford circuit via a stabilizer tableau. Rejects any circuit
/// that uses a gate outside the Clifford group.
#[pyclass(name = "StabilizerBackend", module = "everett_quantum")]
pub struct PyStabilizerBackend;

#[pymethods]
impl PyStabilizerBackend {
    /// Runs `circuit` from `|0...0>` with a default RNG seed.
    #[staticmethod]
    fn run(circuit: &PyCircuit) -> PyResult<PyStabilizerExecution> {
        everett::StabilizerBackend::run(&circuit.0)
            .map(PyStabilizerExecution)
            .map_err(to_py_err)
    }

    /// Runs `circuit` from `|0...0>` with the given RNG seed.
    #[staticmethod]
    fn run_seeded(circuit: &PyCircuit, seed: u64) -> PyResult<PyStabilizerExecution> {
        everett::StabilizerBackend::run_seeded(&circuit.0, seed)
            .map(PyStabilizerExecution)
            .map_err(to_py_err)
    }
}
