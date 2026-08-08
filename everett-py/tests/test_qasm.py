import pytest

from everett_quantum import Circuit, QasmError, StateVectorBackend


def test_round_trip_preserves_fidelity():
    c = Circuit(2)
    c.h(0).cnot(0, 1)
    qasm = c.to_qasm()
    c_back = Circuit.from_qasm(qasm)

    original = StateVectorBackend.run(c).state
    round_tripped = StateVectorBackend.run(c_back).state
    assert round_tripped.fidelity(original) == pytest.approx(1.0, abs=1e-9)


def test_emitted_qasm_contains_expected_gates():
    c = Circuit(2)
    c.h(0).cnot(0, 1)
    qasm = c.to_qasm()
    assert "OPENQASM 3" in qasm
    assert "h q[0]" in qasm
    assert "cx q[0], q[1]" in qasm


def test_invalid_qasm_raises_qasm_error():
    with pytest.raises(QasmError):
        Circuit.from_qasm("this is not qasm")


def test_measurement_round_trips():
    c = Circuit(1, 1)
    c.h(0).measure(0, 0)
    c_back = Circuit.from_qasm(c.to_qasm())
    assert len(c_back) == len(c)
    assert c_back.num_classical == 1
