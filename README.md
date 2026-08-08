# everett

[![CI](https://github.com/hz2/everett/actions/workflows/ci.yml/badge.svg)](https://github.com/hz2/everett/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/hz2/everett/branch/main/graph/badge.svg)](https://codecov.io/gh/hz2/everett)
[![docs.rs](https://docs.rs/everett/badge.svg)](https://docs.rs/everett)

A clean, zero-dependency statevector quantum simulator in Rust.

`everett` represents the quantum state of `n` qubits as a complex vector of
`2^n` amplitudes and applies gates in place over amplitude index-groups, never
by materializing a full `2^n x 2^n` matrix. The name is a nod to the
many-worlds interpretation: a statevector holds the entire branching wavefunction
at once.

## Example

```rust
use everett::prelude::*;

// Bell state: (|00> + |11>) / sqrt(2)
let mut circuit = Circuit::new(2);
circuit.h(0).cnot(0, 1);

let exec = StateVectorBackend::run(&circuit)?;
let state = exec.state();
assert!((state.probability(0b00) - 0.5).abs() < 1e-12);
assert!((state.probability(0b11) - 0.5).abs() < 1e-12);
# Ok::<(), everett::Error>(())
```

## Features

**Three backends**

| Backend | State representation | Best for |
|---|---|---|
| `StateVectorBackend` | `2^n` amplitudes | general simulation up to ~30 qubits |
| `DensityMatrixBackend` | `4^n` density matrix | noise simulation, mixed states |
| `StabilizerBackend` | `O(n^2)` tableau | Clifford circuits on hundreds of qubits |

**Gate set** -- single-qubit: `H`, `X`, `Y`, `Z`, `S`, `T`, `Rx/Ry/Rz`,
`Phase`; two-qubit: `CNOT`, `CZ`, `SWAP`; plus arbitrary controlled gates.

**Measurement** -- projective measurement with Born-rule sampling and
mid-circuit classically-controlled operations.

**Noise** -- uniform depolarizing, Kraus-operator channels, and readout errors
via `NoiseModel`, applied through `DensityMatrixBackend`.

**OpenQASM 3.0** -- import and export circuits with `Circuit::from_qasm` /
`Circuit::to_qasm`.

**Algorithms** -- Bell/GHZ state preparation, quantum teleportation, superdense
coding, quantum Fourier transform, phase estimation, and Hamiltonian simulation
via Trotterization.

## Python bindings

[`everett-py`](everett-py/) is a PyO3 extension exposing `Circuit`, all three
backends, `NoiseModel`, and amplitude/density-matrix data as numpy `complex128`
arrays. It is a separate crate depending on `everett` by path, so the core
crate above keeps its zero-runtime-dependency guarantee.

```python
from everett_quantum import Circuit, StateVectorBackend

c = Circuit(2)
c.h(0).cnot(0, 1)

exec = StateVectorBackend.run(c)
print(exec.state.amplitudes)  # numpy complex128 array
```

See [`everett-py/README.md`](everett-py/README.md) for installation and the
full API.

## Cirq backend

[`cirq-everett`](cirq-everett/) plugs everett into
[Cirq](https://github.com/quantumlib/Cirq) as a `cirq.Sampler`/`Simulator`,
the same pattern `cirq-ionq` and `qsimcirq` use:

```python
import cirq
from cirq_everett import EverettSimulator

q0, q1 = cirq.LineQubit.range(2)
circuit = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.measure(q0, q1, key="m"))
result = EverettSimulator().run(circuit, repetitions=100)
```

See [`cirq-everett/README.md`](cirq-everett/README.md) for details.

## Optional: parallelism

Gate application can be parallelized across amplitude chunks with
[rayon](https://github.com/rayon-rs/rayon). This is off by default to keep the
core dependency-free and Miri-friendly.

```toml
everett = { version = "0.1", features = ["parallel"] }
```

## Development

This project uses Nix flakes. The default shell provides the stable toolchain;
separate shells provide nightly for Miri and the Kani verifier.

```sh
nix develop            # stable toolchain + rust-analyzer
nix flake check        # build, clippy, fmt, tests, doctests

nix develop .#miri     # nightly + miri
nix develop .#kani     # kani bounded formal verification
nix develop .#python   # python3 + maturin, for everett-py
```

Without Nix, a standard `cargo` toolchain (1.85+) works for everything except
Miri and Kani.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
