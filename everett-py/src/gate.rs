//! `Gate1`/`Gate2` bindings: gate matrices and their named constructors.

use numpy::{Complex64 as NpComplex64, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::convert::{matrix_to_pyarray2, pyarray2_to_square_matrix};

/// A single-qubit gate: a 2x2 complex unitary matrix.
#[pyclass(
    name = "Gate1",
    module = "everett_quantum",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyGate1(pub(crate) everett::Gate1);

#[pymethods]
impl PyGate1 {
    /// Builds a gate from a 2x2 numpy `complex128` matrix.
    #[new]
    // pyo3 argument extraction needs the owned `PyReadonlyArray2`; it cannot
    // bind a Python argument directly to `&PyReadonlyArray2`.
    #[allow(clippy::needless_pass_by_value)]
    fn new(matrix: PyReadonlyArray2<'_, NpComplex64>) -> PyResult<Self> {
        let m = pyarray2_to_square_matrix(&matrix, 2)?;
        Ok(Self(everett::Gate1::new(m[0], m[1], m[2], m[3])))
    }

    #[staticmethod]
    fn id() -> Self {
        Self(everett::Gate1::id())
    }
    #[staticmethod]
    fn x() -> Self {
        Self(everett::Gate1::x())
    }
    #[staticmethod]
    fn y() -> Self {
        Self(everett::Gate1::y())
    }
    #[staticmethod]
    fn z() -> Self {
        Self(everett::Gate1::z())
    }
    #[staticmethod]
    fn h() -> Self {
        Self(everett::Gate1::h())
    }
    #[staticmethod]
    fn s() -> Self {
        Self(everett::Gate1::s())
    }
    #[staticmethod]
    fn t() -> Self {
        Self(everett::Gate1::t())
    }
    #[staticmethod]
    fn rx(theta: f64) -> Self {
        Self(everett::Gate1::rx(theta))
    }
    #[staticmethod]
    fn ry(theta: f64) -> Self {
        Self(everett::Gate1::ry(theta))
    }
    #[staticmethod]
    fn rz(theta: f64) -> Self {
        Self(everett::Gate1::rz(theta))
    }
    #[staticmethod]
    fn phase(lambda: f64) -> Self {
        Self(everett::Gate1::phase(lambda))
    }

    /// The conjugate transpose, `U^dagger`.
    fn adjoint(&self) -> Self {
        Self(self.0.adjoint())
    }

    /// The matrix product `self * other` (apply `other` then `self`).
    fn compose(&self, other: &Self) -> Self {
        Self(self.0.compose(&other.0))
    }

    #[pyo3(signature = (eps=1e-9))]
    fn is_identity(&self, eps: f64) -> bool {
        self.0.is_identity(eps)
    }

    #[pyo3(signature = (eps=1e-9))]
    fn is_unitary(&self, eps: f64) -> bool {
        self.0.is_unitary(eps)
    }

    /// The matrix as a 2x2 numpy `complex128` array.
    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<NpComplex64>> {
        matrix_to_pyarray2(py, &self.0.m, 2)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    fn __repr__(&self) -> String {
        format!("Gate1({:?})", self.0.m)
    }
}

/// A two-qubit gate: a 4x4 complex unitary matrix.
#[pyclass(
    name = "Gate2",
    module = "everett_quantum",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyGate2(pub(crate) everett::Gate2);

#[pymethods]
impl PyGate2 {
    /// Builds a gate from a 4x4 numpy `complex128` matrix.
    // pyo3 argument extraction needs the owned `PyReadonlyArray2`; it cannot
    // bind a Python argument directly to `&PyReadonlyArray2`.
    #[allow(clippy::needless_pass_by_value)]
    #[new]
    fn new(matrix: PyReadonlyArray2<'_, NpComplex64>) -> PyResult<Self> {
        let m = pyarray2_to_square_matrix(&matrix, 4)?;
        let arr: [everett::Complex64; 16] = m.try_into().expect("checked as 4x4 above");
        Ok(Self(everett::Gate2::new(arr)))
    }

    #[staticmethod]
    fn cnot() -> Self {
        Self(everett::Gate2::cnot())
    }
    #[staticmethod]
    fn cz() -> Self {
        Self(everett::Gate2::cz())
    }
    #[staticmethod]
    fn swap() -> Self {
        Self(everett::Gate2::swap())
    }

    /// Lifts a single-qubit gate into a controlled two-qubit gate.
    #[staticmethod]
    fn controlled(u: &PyGate1) -> Self {
        Self(everett::Gate2::controlled(&u.0))
    }

    /// The conjugate transpose, `U^dagger`.
    fn adjoint(&self) -> Self {
        Self(self.0.adjoint())
    }

    #[pyo3(signature = (eps=1e-9))]
    fn is_unitary(&self, eps: f64) -> bool {
        self.0.is_unitary(eps)
    }

    /// The matrix as a 4x4 numpy `complex128` array.
    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<NpComplex64>> {
        matrix_to_pyarray2(py, &self.0.m, 4)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    fn __repr__(&self) -> String {
        format!("Gate2({:?})", self.0.m)
    }
}
