//! `State` binding: the pure statevector.

use numpy::{Complex64 as NpComplex64, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyComplex;

use crate::convert::{amps_to_pyarray1, pyarray1_to_amps, to_py_err};

/// The pure state of an `n`-qubit system: a complex vector of `2^n` amplitudes.
#[pyclass(name = "State", module = "everett_quantum", skip_from_py_object)]
#[derive(Clone)]
pub struct PyState(pub(crate) everett::State);

#[pymethods]
impl PyState {
    /// Builds a state from an explicit amplitude vector (must have power-of-two length).
    // pyo3 argument extraction needs the owned `PyReadonlyArray1`.
    #[allow(clippy::needless_pass_by_value)]
    #[new]
    fn new(amplitudes: PyReadonlyArray1<'_, NpComplex64>) -> PyResult<Self> {
        let amps = pyarray1_to_amps(&amplitudes);
        everett::State::from_amplitudes(amps)
            .map(Self)
            .map_err(to_py_err)
    }

    /// The all-zeros state `|0...0>` of `n` qubits.
    #[staticmethod]
    fn zero(n: usize) -> Self {
        Self(everett::State::zero(n))
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.0.dim()
    }

    /// The amplitudes as a 1-D numpy `complex128` array.
    #[getter]
    fn amplitudes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<NpComplex64>> {
        amps_to_pyarray1(py, self.0.amplitudes())
    }

    fn norm_sqr(&self) -> f64 {
        self.0.norm_sqr()
    }

    /// Rescales the state to unit norm, in place.
    fn normalize(&mut self) {
        self.0.normalize();
    }

    fn probability(&self, basis: usize) -> f64 {
        self.0.probability(basis)
    }

    fn overlap<'py>(&self, py: Python<'py>, other: &Self) -> Bound<'py, PyComplex> {
        let z = self.0.overlap(&other.0);
        PyComplex::from_doubles(py, z.re, z.im)
    }

    fn fidelity(&self, other: &Self) -> f64 {
        self.0.fidelity(&other.0)
    }

    /// The Bloch-sphere vector `(x, y, z)` of a single qubit.
    fn bloch_vector(&self, qubit: usize) -> (f64, f64, f64) {
        let [x, y, z] = self.0.bloch_vector(qubit);
        (x, y, z)
    }

    fn __repr__(&self) -> String {
        format!("State(num_qubits={})", self.0.num_qubits())
    }
}
