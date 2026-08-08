import numpy as np
import pytest

from everett_quantum import (
    Circuit,
    DensityMatrixBackend,
    EverettError,
    NoiseModel,
    StabilizerBackend,
    StateVectorBackend,
)


def bell_circuit():
    c = Circuit(2)
    c.h(0).cnot(0, 1)
    return c


def test_statevector_bell_state_probabilities():
    exec_ = StateVectorBackend.run(bell_circuit())
    assert exec_.state.probability(0b00) == pytest.approx(0.5, abs=1e-12)
    assert exec_.state.probability(0b11) == pytest.approx(0.5, abs=1e-12)
    assert exec_.state.probability(0b01) == pytest.approx(0.0, abs=1e-12)


def test_statevector_run_seeded_is_reproducible():
    c = Circuit(1, 1)
    c.h(0).measure(0, 0)
    a = StateVectorBackend.run_seeded(c, 7)
    b = StateVectorBackend.run_seeded(c, 7)
    assert a.classical == b.classical


def test_amplitudes_are_complex128_numpy_array():
    exec_ = StateVectorBackend.run(bell_circuit())
    amps = exec_.state.amplitudes
    assert isinstance(amps, np.ndarray)
    assert amps.dtype == np.complex128
    assert amps.shape == (4,)


def test_density_matrix_ideal_matches_statevector():
    c = bell_circuit()
    sv = StateVectorBackend.run(c)
    dm = DensityMatrixBackend.run(c)
    for basis in range(4):
        assert dm.density_matrix.probability(basis) == pytest.approx(
            sv.state.probability(basis), abs=1e-10
        )


def test_density_matrix_noise_reduces_purity():
    noise = NoiseModel.uniform_depolarizing(0.05)
    exec_ = DensityMatrixBackend.run_with_noise(bell_circuit(), noise)
    assert exec_.density_matrix.purity() < 1.0
    assert exec_.density_matrix.trace() == pytest.approx(1.0, abs=1e-9)


def test_stabilizer_ghz_has_n_generators():
    c = Circuit(4)
    c.h(0).cnot(0, 1).cnot(1, 2).cnot(2, 3)
    exec_ = StabilizerBackend.run(c)
    assert len(exec_.generators) == 4


def test_stabilizer_rejects_non_clifford_gate():
    c = Circuit(1)
    c.t(0)
    with pytest.raises(EverettError):
        StabilizerBackend.run(c)


def test_stabilizer_large_ghz_is_feasible():
    # 200 qubits: infeasible for the statevector backend, routine here.
    n = 200
    c = Circuit(n)
    c.h(0)
    for k in range(n - 1):
        c.cnot(k, k + 1)
    exec_ = StabilizerBackend.run(c)
    assert len(exec_.generators) == n


def test_stabilizer_generator_expectation_is_one():
    c = Circuit(2)
    c.h(0).cnot(0, 1)
    stab = StabilizerBackend.run(c)
    sv = StateVectorBackend.run(c)
    for g in stab.generators:
        assert g.expectation(sv.state) == pytest.approx(1.0, abs=1e-9)


def test_bell_measurement_is_correlated():
    c = Circuit(2, 2)
    c.h(0).cnot(0, 1).measure(0, 0).measure(1, 1)
    for seed in range(16):
        exec_ = StabilizerBackend.run_seeded(c, seed)
        assert exec_.classical[0] == exec_.classical[1]
