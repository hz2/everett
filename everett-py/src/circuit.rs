//! `Circuit` binding: the fluent builder, mirrored 1:1 onto the Rust API.
//!
//! Builder methods take a `PyRefMut<Self>` and return it, so Python call sites
//! chain exactly like the Rust ones: `c.h(0).cnot(0, 1)`.

use pyo3::prelude::*;

use crate::convert::to_py_err;
use crate::gate::{PyGate1, PyGate2};

/// A quantum circuit: an ordered list of operations over `n` qubits and some
/// number of classical bits.
#[pyclass(name = "Circuit", module = "everett_quantum", skip_from_py_object)]
#[derive(Clone)]
pub struct PyCircuit(pub(crate) everett::Circuit);

#[pymethods]
impl PyCircuit {
    #[new]
    #[pyo3(signature = (num_qubits, num_classical=0))]
    fn new(num_qubits: usize, num_classical: usize) -> Self {
        Self(everett::Circuit::with_classical(num_qubits, num_classical))
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits()
    }

    #[getter]
    fn num_classical(&self) -> usize {
        self.0.num_classical()
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    // --- named single-qubit gates --------------------------------------------

    fn h(mut slf: PyRefMut<'_, Self>, q: usize) -> PyRefMut<'_, Self> {
        slf.0.h(q);
        slf
    }
    fn x(mut slf: PyRefMut<'_, Self>, q: usize) -> PyRefMut<'_, Self> {
        slf.0.x(q);
        slf
    }
    fn y(mut slf: PyRefMut<'_, Self>, q: usize) -> PyRefMut<'_, Self> {
        slf.0.y(q);
        slf
    }
    fn z(mut slf: PyRefMut<'_, Self>, q: usize) -> PyRefMut<'_, Self> {
        slf.0.z(q);
        slf
    }
    fn s(mut slf: PyRefMut<'_, Self>, q: usize) -> PyRefMut<'_, Self> {
        slf.0.s(q);
        slf
    }
    fn t(mut slf: PyRefMut<'_, Self>, q: usize) -> PyRefMut<'_, Self> {
        slf.0.t(q);
        slf
    }
    fn rx(mut slf: PyRefMut<'_, Self>, q: usize, theta: f64) -> PyRefMut<'_, Self> {
        slf.0.rx(q, theta);
        slf
    }
    fn ry(mut slf: PyRefMut<'_, Self>, q: usize, theta: f64) -> PyRefMut<'_, Self> {
        slf.0.ry(q, theta);
        slf
    }
    fn rz(mut slf: PyRefMut<'_, Self>, q: usize, theta: f64) -> PyRefMut<'_, Self> {
        slf.0.rz(q, theta);
        slf
    }
    fn phase(mut slf: PyRefMut<'_, Self>, q: usize, lambda: f64) -> PyRefMut<'_, Self> {
        slf.0.phase(q, lambda);
        slf
    }

    // --- named two-qubit gates -----------------------------------------------

    fn cnot(mut slf: PyRefMut<'_, Self>, control: usize, target: usize) -> PyRefMut<'_, Self> {
        slf.0.cnot(control, target);
        slf
    }
    fn cz(mut slf: PyRefMut<'_, Self>, a: usize, b: usize) -> PyRefMut<'_, Self> {
        slf.0.cz(a, b);
        slf
    }
    fn swap(mut slf: PyRefMut<'_, Self>, a: usize, b: usize) -> PyRefMut<'_, Self> {
        slf.0.swap(a, b);
        slf
    }

    // --- the escape hatch: arbitrary gates and multi-control ------------------

    fn gate1<'py>(
        mut slf: PyRefMut<'py, Self>,
        gate: &PyGate1,
        target: usize,
    ) -> PyRefMut<'py, Self> {
        slf.0.gate1(gate.0, target);
        slf
    }
    fn gate2<'py>(
        mut slf: PyRefMut<'py, Self>,
        gate: &PyGate2,
        a: usize,
        b: usize,
    ) -> PyRefMut<'py, Self> {
        slf.0.gate2(gate.0, a, b);
        slf
    }
    // pyo3 argument extraction needs the owned `Vec` to collect a Python list into.
    #[allow(clippy::needless_pass_by_value)]
    fn controlled<'py>(
        mut slf: PyRefMut<'py, Self>,
        controls: Vec<usize>,
        gate: &PyGate1,
        target: usize,
    ) -> PyRefMut<'py, Self> {
        slf.0.controlled(&controls, gate.0, target);
        slf
    }
    fn compose<'py>(mut slf: PyRefMut<'py, Self>, sub: &Self) -> PyRefMut<'py, Self> {
        slf.0.compose(&sub.0);
        slf
    }

    // --- measurement and classical control -------------------------------------

    fn measure(mut slf: PyRefMut<'_, Self>, qubit: usize, into: usize) -> PyRefMut<'_, Self> {
        slf.0.measure(qubit, into);
        slf
    }
    fn x_if(mut slf: PyRefMut<'_, Self>, bit: usize, q: usize) -> PyRefMut<'_, Self> {
        slf.0.x_if(bit, q);
        slf
    }
    fn z_if(mut slf: PyRefMut<'_, Self>, bit: usize, q: usize) -> PyRefMut<'_, Self> {
        slf.0.z_if(bit, q);
        slf
    }

    // --- validation, QASM, copying, dunders -----------------------------------

    fn validate(&self) -> PyResult<()> {
        self.0.validate().map_err(to_py_err)
    }

    fn to_qasm(&self) -> PyResult<String> {
        self.0.to_qasm().map_err(to_py_err)
    }

    #[staticmethod]
    fn from_qasm(src: &str) -> PyResult<Self> {
        everett::Circuit::from_qasm(src)
            .map(Self)
            .map_err(to_py_err)
    }

    /// Returns an independent copy of this circuit.
    fn copy(&self) -> Self {
        self.clone()
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    fn __repr__(&self) -> String {
        format!(
            "Circuit(num_qubits={}, num_classical={}, len={})",
            self.0.num_qubits(),
            self.0.num_classical(),
            self.0.len()
        )
    }
}
