//! `DensityMatrix` binding: the mixed-state `2^n x 2^n` matrix.

use numpy::{Complex64 as NpComplex64, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyComplex;

use crate::convert::{matrix_to_pyarray2, pyarray1_to_amps, to_py_err};

/// The mixed state of an `n`-qubit system: a `2^n x 2^n` density matrix.
#[pyclass(
    name = "DensityMatrix",
    module = "everett_quantum",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyDensityMatrix(pub(crate) everett::DensityMatrix);

#[pymethods]
impl PyDensityMatrix {
    /// The all-zeros pure state `|0...0><0...0|` for `n` qubits.
    #[staticmethod]
    fn zero(n: usize) -> Self {
        Self(everett::DensityMatrix::zero(n))
    }

    /// Builds `rho = |psi><psi|` from a pure statevector.
    // pyo3 argument extraction needs the owned `PyReadonlyArray1`.
    #[allow(clippy::needless_pass_by_value)]
    #[staticmethod]
    fn from_statevector(amplitudes: PyReadonlyArray1<'_, NpComplex64>) -> PyResult<Self> {
        let amps = pyarray1_to_amps(&amplitudes);
        everett::DensityMatrix::from_statevector(&amps)
            .map(Self)
            .map_err(to_py_err)
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.0.dim()
    }

    /// The matrix as a `dim x dim` numpy `complex128` array.
    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<NpComplex64>> {
        matrix_to_pyarray2(py, self.0.data(), self.0.dim())
    }

    fn get<'py>(&self, py: Python<'py>, i: usize, j: usize) -> Bound<'py, PyComplex> {
        let z = self.0.get(i, j);
        PyComplex::from_doubles(py, z.re, z.im)
    }

    fn trace(&self) -> f64 {
        self.0.trace()
    }

    fn purity(&self) -> f64 {
        self.0.purity()
    }

    fn probability(&self, basis: usize) -> f64 {
        self.0.probability(basis)
    }

    /// `Tr(O rho)` for a single-qubit Pauli observable, one of `'X'`, `'Y'`, `'Z'`, `'I'`.
    fn expectation_pauli(&self, qubit: usize, observable: char) -> f64 {
        self.0.expectation_pauli(qubit, observable)
    }

    /// Traces out every qubit but `qubit`, returning its reduced 2x2 density matrix.
    fn partial_trace_1q<'py>(
        &self,
        py: Python<'py>,
        qubit: usize,
    ) -> Bound<'py, PyArray2<NpComplex64>> {
        let reduced = self.0.partial_trace_1q(qubit);
        matrix_to_pyarray2(py, &reduced, 2)
    }

    fn __repr__(&self) -> String {
        format!("DensityMatrix(num_qubits={})", self.0.num_qubits())
    }
}
