//! Python bindings for everett, built with `PyO3`.

mod backend;
mod circuit;
mod convert;
mod density;
mod gate;
mod noise;
mod state;

use pyo3::prelude::*;

#[pymodule]
fn _everett(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("EverettError", m.py().get_type::<convert::EverettError>())?;
    m.add("QasmError", m.py().get_type::<convert::QasmError>())?;
    m.add_class::<circuit::PyCircuit>()?;
    m.add_class::<gate::PyGate1>()?;
    m.add_class::<gate::PyGate2>()?;
    m.add_class::<state::PyState>()?;
    m.add_class::<density::PyDensityMatrix>()?;
    m.add_class::<noise::PyChannel>()?;
    m.add_class::<noise::PyNoiseModel>()?;
    m.add_class::<backend::PyExecution>()?;
    m.add_class::<backend::PyStateVectorBackend>()?;
    m.add_class::<backend::PyDensityMatrixExecution>()?;
    m.add_class::<backend::PyDensityMatrixBackend>()?;
    m.add_class::<backend::PyPauliString>()?;
    m.add_class::<backend::PyStabilizerExecution>()?;
    m.add_class::<backend::PyStabilizerBackend>()?;
    Ok(())
}
