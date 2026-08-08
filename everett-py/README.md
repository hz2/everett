# everett-quantum

Python bindings for [everett](https://github.com/hz2/everett), a zero-dependency
Rust statevector quantum simulator.

```python
from everett_quantum import Circuit, StateVectorBackend

c = Circuit(2)
c.h(0).cnot(0, 1)

exec = StateVectorBackend.run(c)
print(exec.state.amplitudes)
```

Built with [PyO3](https://pyo3.rs) and [maturin](https://www.maturin.rs).
