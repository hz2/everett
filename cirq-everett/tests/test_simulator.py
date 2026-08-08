import cirq
import numpy as np
import pytest
from cirq_everett import EverettSimulator

REF = cirq.Simulator()


def assert_matches_cirq(circuit: cirq.Circuit) -> None:
    expected = REF.simulate(circuit).final_state_vector
    actual = EverettSimulator().simulate(circuit).final_state_vector
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_bell_state_matches_cirq_simulator():
    q0, q1 = cirq.LineQubit.range(2)
    assert_matches_cirq(cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1)))


def test_asymmetric_circuit_catches_qubit_order_bugs():
    # X only on q1, H only on q2: if the qubit index mapping were backwards,
    # this would silently apply the gates to the wrong physical qubits.
    q0, q1, q2 = cirq.LineQubit.range(3)
    assert_matches_cirq(cirq.Circuit(cirq.X(q1), cirq.H(q2)))


def test_ghz_state_matches_cirq_simulator():
    q0, q1, q2 = cirq.LineQubit.range(3)
    assert_matches_cirq(cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.CNOT(q1, q2)))


def test_named_gate_set_matches_cirq_simulator():
    q0, q1 = cirq.LineQubit.range(2)
    assert_matches_cirq(
        cirq.Circuit(
            cirq.X(q0),
            cirq.Y(q1),
            cirq.Z(q0),
            cirq.H(q1),
            cirq.S(q0),
            cirq.T(q1),
            cirq.SWAP(q0, q1),
            cirq.CZ(q0, q1),
        )
    )


def test_rotation_gates_match_cirq_simulator():
    q0, q1, q2 = cirq.LineQubit.range(3)
    assert_matches_cirq(
        cirq.Circuit(cirq.rx(0.3).on(q0), cirq.ry(1.1).on(q1), cirq.rz(2.4).on(q2))
    )


def test_toffoli_decomposes_and_matches_cirq_simulator():
    q0, q1, q2 = cirq.LineQubit.range(3)
    assert_matches_cirq(cirq.Circuit(cirq.X(q0), cirq.X(q1), cirq.TOFFOLI(q0, q1, q2)))


def test_random_matrix_gate_escape_hatch_matches_cirq_simulator():
    q0 = cirq.LineQubit(0)
    u = cirq.testing.random_unitary(2, random_state=1234)
    assert_matches_cirq(cirq.Circuit(cirq.MatrixGate(u).on(q0)))


def test_random_two_qubit_matrix_gate_matches_cirq_simulator():
    q0, q1 = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=5678)
    assert_matches_cirq(cirq.Circuit(cirq.MatrixGate(u).on(q0, q1)))


def test_sampling_only_produces_correlated_outcomes():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.measure(q0, q1, key="m"))
    result = EverettSimulator().run(circuit, repetitions=200)
    hist = result.histogram(key="m")
    assert set(hist.keys()) <= {0, 3}
    assert sum(hist.values()) == 200
    assert hist[0] > 0 and hist[3] > 0  # both outcomes should appear at n=200


def test_deterministic_circuit_sampling_matches_cirq():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.X(q0), cirq.measure(q0, q1, key="m"))
    result = EverettSimulator().run(circuit, repetitions=10)
    expected = REF.run(circuit, repetitions=10)
    np.testing.assert_array_equal(result.measurements["m"], expected.measurements["m"])


def test_invert_mask_is_applied():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(q0), cirq.measure(q0, key="m", invert_mask=(True,)))
    result = EverettSimulator().run(circuit, repetitions=5)
    assert (result.measurements["m"] == 0).all()


def test_repeated_measurement_key_shape():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(
        cirq.X(q0), cirq.measure(q0, key="m"), cirq.X(q0), cirq.measure(q0, key="m")
    )
    result = EverettSimulator().run(circuit, repetitions=3)
    records = result.records["m"]
    assert records.shape == (3, 2, 1)
    assert (records[:, 0, 0] == 1).all()
    assert (records[:, 1, 0] == 0).all()


def test_compute_amplitudes_matches_cirq_simulator():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1))
    bitstrings = [0, 1, 2, 3]
    actual = EverettSimulator().compute_amplitudes(circuit, bitstrings=bitstrings)
    expected = REF.compute_amplitudes(circuit, bitstrings=bitstrings)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_compute_amplitudes_rejects_measurement():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q0), cirq.measure(q0, key="m"))
    with pytest.raises(ValueError):
        EverettSimulator().compute_amplitudes(circuit, bitstrings=[0, 1])


def test_seeded_simulator_is_reproducible():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.measure(q0, q1, key="m"))
    a = EverettSimulator(seed=42).run(circuit, repetitions=50)
    b = EverettSimulator(seed=42).run(circuit, repetitions=50)
    np.testing.assert_array_equal(a.measurements["m"], b.measurements["m"])
