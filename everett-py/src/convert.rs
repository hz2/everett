//! Conversions across the Rust/Python boundary: `everett::Complex64` <-> numpy
//! `complex128`, and `everett::Error` -> Python exceptions.

use numpy::{
    Complex64 as NpComplex64, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;

create_exception!(
    _everett,
    EverettError,
    PyException,
    "Base exception for errors raised by everett."
);
create_exception!(
    _everett,
    QasmError,
    EverettError,
    "An OpenQASM 3 parse or emit error."
);

/// Maps an `everett::Error` to the appropriate Python exception.
// takes `e` by value so it can be used directly as `.map_err(to_py_err)` at call
// sites, without an extra closure just to borrow.
#[allow(clippy::needless_pass_by_value)]
pub fn to_py_err(e: everett::Error) -> PyErr {
    match e {
        everett::Error::Qasm { .. } => QasmError::new_err(e.to_string()),
        _ => EverettError::new_err(e.to_string()),
    }
}

#[inline]
fn to_np(z: everett::Complex64) -> NpComplex64 {
    NpComplex64::new(z.re, z.im)
}

#[inline]
fn from_np(z: NpComplex64) -> everett::Complex64 {
    everett::Complex64::new(z.re, z.im)
}

/// Copies an amplitude slice into a new 1-D numpy `complex128` array.
pub fn amps_to_pyarray1<'py>(
    py: Python<'py>,
    amps: &[everett::Complex64],
) -> Bound<'py, PyArray1<NpComplex64>> {
    let v: Vec<NpComplex64> = amps.iter().copied().map(to_np).collect();
    PyArray1::from_vec(py, v)
}

/// Copies a `dim x dim` row-major matrix into a new 2-D numpy `complex128` array.
pub fn matrix_to_pyarray2<'py>(
    py: Python<'py>,
    data: &[everett::Complex64],
    dim: usize,
) -> Bound<'py, PyArray2<NpComplex64>> {
    let rows: Vec<Vec<NpComplex64>> = data
        .chunks_exact(dim)
        .map(|row| row.iter().copied().map(to_np).collect())
        .collect();
    // chunks_exact never panics here: callers always pass data.len() == dim * dim.
    PyArray2::from_vec2(py, &rows).expect("row lengths are uniform by construction")
}

/// Reads a 1-D numpy `complex128` array into a fresh `Vec<everett::Complex64>`.
pub fn pyarray1_to_amps(arr: &PyReadonlyArray1<'_, NpComplex64>) -> Vec<everett::Complex64> {
    arr.as_array().iter().copied().map(from_np).collect()
}

/// Reads a square numpy `complex128` array into a row-major `Vec<everett::Complex64>`,
/// checking it is exactly `expected_dim x expected_dim`.
pub fn pyarray2_to_square_matrix(
    arr: &PyReadonlyArray2<'_, NpComplex64>,
    expected_dim: usize,
) -> PyResult<Vec<everett::Complex64>> {
    let shape = arr.shape();
    if shape != [expected_dim, expected_dim] {
        return Err(PyValueError::new_err(format!(
            "expected a {expected_dim}x{expected_dim} matrix, got shape {shape:?}"
        )));
    }
    let view = arr.as_array();
    Ok(view.iter().copied().map(from_np).collect())
}
