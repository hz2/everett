# cirq-everett

A [Cirq](https://github.com/quantumlib/Cirq) simulator backend for
[everett](https://github.com/hz2/everett), following the same integration
pattern as `cirq-ionq` and `qsimcirq`: `EverettSimulator` implements Cirq's
`Sampler`/`Simulator` interfaces, backed by everett's Rust statevector engine.

```python
import cirq
from cirq_everett import EverettSimulator

q0, q1 = cirq.LineQubit.range(2)
circuit = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.measure(q0, q1, key="m"))

sim = EverettSimulator()
result = sim.run(circuit, repetitions=100)
print(result.histogram(key="m"))
```

## Development

`everett-quantum` is not yet published to PyPI, so install it from the
sibling crate first:

```sh
pip install -e ../everett-py
pip install -e ".[test]"
pytest
```
