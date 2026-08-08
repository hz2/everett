import pytest

from everett_quantum import Circuit, EverettError, StateVectorBackend


def test_fluent_chaining_returns_same_circuit():
    c = Circuit(2)
    result = c.h(0).cnot(0, 1)
    assert result is c
    assert len(c) == 2
    assert not c.is_empty()


def test_default_has_no_classical_bits():
    c = Circuit(3)
    assert c.num_qubits == 3
    assert c.num_classical == 0


def test_with_classical_bits():
    c = Circuit(2, 2)
    assert c.num_classical == 2


def test_out_of_range_qubit_is_rejected():
    c = Circuit(2)
    c.h(5)
    with pytest.raises(EverettError):
        c.validate()


def test_duplicate_qubit_in_two_qubit_gate_is_rejected():
    c = Circuit(2)
    c.cnot(1, 1)
    with pytest.raises(EverettError):
        c.validate()


def test_compose_inlines_ops():
    sub = Circuit(2)
    sub.h(0).cnot(0, 1)
    c = Circuit(2)
    c.compose(sub).x(0)
    assert len(c) == 3


def test_copy_is_independent():
    c = Circuit(2)
    c.h(0)
    c2 = c.copy()
    c2.x(1)
    assert len(c) == 1
    assert len(c2) == 2


def test_equality_compares_structure():
    a = Circuit(2)
    a.h(0).cnot(0, 1)
    b = Circuit(2)
    b.h(0).cnot(0, 1)
    assert a == b
    b.x(0)
    assert a != b


def test_repr_is_informative():
    c = Circuit(2, 1)
    c.h(0)
    r = repr(c)
    assert "num_qubits=2" in r
    assert "num_classical=1" in r


def test_teleportation_style_classical_feedforward():
    # x_if/z_if are the primitives that make teleportation expressible.
    c = Circuit(3, 2)
    c.h(1).cnot(1, 2)  # bell pair between qubits 1, 2
    c.cnot(0, 1).h(0)
    c.measure(0, 0).measure(1, 1)
    c.x_if(1, 2).z_if(0, 2)
    assert StateVectorBackend.run(c) is not None
