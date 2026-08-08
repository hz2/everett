//! `NoiseModel`/`Channel` bindings.
//!
//! Kraus operators are represented at the Python boundary as plain 2x2 numpy
//! `complex128` arrays rather than a dedicated wrapper class; `KrausOp` in Rust
//! is itself just such a matrix with no behavior of its own.

use numpy::{Complex64 as NpComplex64, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::convert::{matrix_to_pyarray2, pyarray2_to_square_matrix};
use everett::density::KrausOp;
use everett::noise::Channel;

fn kraus_ops_to_pylist<'py>(
    py: Python<'py>,
    ops: &[KrausOp],
) -> Vec<Bound<'py, PyArray2<NpComplex64>>> {
    ops.iter()
        .map(|k| matrix_to_pyarray2(py, &k.0, 2))
        .collect()
}

// pyo3 argument extraction (at the `custom` call site) needs an owned `Vec`.
#[allow(clippy::needless_pass_by_value)]
fn pylist_to_kraus_ops(ops: Vec<PyReadonlyArray2<'_, NpComplex64>>) -> PyResult<Vec<KrausOp>> {
    ops.iter()
        .map(|arr| {
            let m = pyarray2_to_square_matrix(arr, 2)?;
            let arr4: [everett::Complex64; 4] = m.try_into().expect("checked as 2x2 above");
            Ok(KrausOp(arr4))
        })
        .collect()
}

/// A quantum noise channel, parameterized by a single error probability (or,
/// for [`PyChannel::custom`], an explicit set of Kraus operators).
#[pyclass(name = "Channel", module = "everett_quantum", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyChannel(pub(crate) Channel);

#[pymethods]
impl PyChannel {
    #[staticmethod]
    fn depolarizing(p: f64) -> Self {
        Self(Channel::Depolarizing(p))
    }
    #[staticmethod]
    fn amplitude_damping(gamma: f64) -> Self {
        Self(Channel::AmplitudeDamping(gamma))
    }
    #[staticmethod]
    fn phase_damping(lambda: f64) -> Self {
        Self(Channel::PhaseDamping(lambda))
    }
    #[staticmethod]
    fn bit_flip(p: f64) -> Self {
        Self(Channel::BitFlip(p))
    }
    #[staticmethod]
    fn dephasing(p: f64) -> Self {
        Self(Channel::Dephasing(p))
    }

    /// A channel from explicit Kraus operators (each a 2x2 numpy `complex128`
    /// array). Callers are responsible for `sum_k K_k^dagger K_k = I`.
    #[staticmethod]
    fn custom(kraus_ops: Vec<PyReadonlyArray2<'_, NpComplex64>>) -> PyResult<Self> {
        Ok(Self(Channel::Custom(pylist_to_kraus_ops(kraus_ops)?)))
    }

    /// Expands the channel into its Kraus operators, each a 2x2 numpy array.
    fn kraus_ops<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray2<NpComplex64>>> {
        kraus_ops_to_pylist(py, &self.0.kraus_ops())
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            Channel::Depolarizing(p) => format!("Channel.depolarizing({p})"),
            Channel::AmplitudeDamping(g) => format!("Channel.amplitude_damping({g})"),
            Channel::PhaseDamping(l) => format!("Channel.phase_damping({l})"),
            Channel::BitFlip(p) => format!("Channel.bit_flip({p})"),
            Channel::Dephasing(p) => format!("Channel.dephasing({p})"),
            Channel::Custom(ops) => format!("Channel.custom(<{} Kraus operators>)", ops.len()),
        }
    }
}

/// Specifies what noise to apply after gates and during measurement, for the
/// density-matrix backend.
#[pyclass(name = "NoiseModel", module = "everett_quantum", skip_from_py_object)]
#[derive(Clone)]
pub struct PyNoiseModel(pub(crate) everett::NoiseModel);

#[pymethods]
impl PyNoiseModel {
    /// Builds a noise model directly from its three components.
    #[new]
    #[pyo3(signature = (after_1q=None, after_2q=None, readout_error=0.0))]
    fn new(after_1q: Option<PyChannel>, after_2q: Option<PyChannel>, readout_error: f64) -> Self {
        Self(everett::NoiseModel {
            after_1q: after_1q.map(|c| c.0),
            after_2q: after_2q.map(|c| c.0),
            readout_error,
        })
    }

    /// No noise at all.
    #[staticmethod]
    fn ideal() -> Self {
        Self(everett::NoiseModel::ideal())
    }
    #[staticmethod]
    fn uniform_depolarizing(p: f64) -> Self {
        Self(everett::NoiseModel::uniform_depolarizing(p))
    }
    #[staticmethod]
    fn amplitude_damping(gamma: f64) -> Self {
        Self(everett::NoiseModel::amplitude_damping(gamma))
    }
    #[staticmethod]
    fn phase_damping(lambda: f64) -> Self {
        Self(everett::NoiseModel::phase_damping(lambda))
    }
    #[staticmethod]
    fn bit_flip(p: f64) -> Self {
        Self(everett::NoiseModel::bit_flip(p))
    }
    #[staticmethod]
    fn dephasing(p: f64) -> Self {
        Self(everett::NoiseModel::dephasing(p))
    }

    #[getter]
    fn after_1q(&self) -> Option<PyChannel> {
        self.0.after_1q.clone().map(PyChannel)
    }
    #[setter]
    fn set_after_1q(&mut self, value: Option<PyChannel>) {
        self.0.after_1q = value.map(|c| c.0);
    }

    #[getter]
    fn after_2q(&self) -> Option<PyChannel> {
        self.0.after_2q.clone().map(PyChannel)
    }
    #[setter]
    fn set_after_2q(&mut self, value: Option<PyChannel>) {
        self.0.after_2q = value.map(|c| c.0);
    }

    #[getter]
    fn readout_error(&self) -> f64 {
        self.0.readout_error
    }
    #[setter]
    fn set_readout_error(&mut self, value: f64) {
        self.0.readout_error = value;
    }

    fn __repr__(&self) -> String {
        format!(
            "NoiseModel(after_1q={}, after_2q={}, readout_error={})",
            self.0.after_1q.is_some(),
            self.0.after_2q.is_some(),
            self.0.readout_error
        )
    }
}
