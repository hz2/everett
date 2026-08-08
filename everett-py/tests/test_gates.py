import numpy as np
import pytest

from everett_quantum import Gate1, Gate2


@pytest.mark.parametrize(
    "gate",
    [Gate1.x(), Gate1.y(), Gate1.z(), Gate1.h(), Gate1.s(), Gate1.t()],
)
def test_named_single_qubit_gates_are_unitary(gate):
    assert gate.is_unitary()


def test_pauli_x_is_its_own_inverse():
    assert Gate1.x().compose(Gate1.x()).is_identity()


def test_s_squared_is_z_up_to_adjoint():
    s2 = Gate1.s().compose(Gate1.s())
    assert s2.compose(Gate1.z().adjoint()).is_identity()


def test_two_qubit_named_gates_are_unitary():
    for gate in [Gate2.cnot(), Gate2.cz(), Gate2.swap()]:
        assert gate.is_unitary()


def test_controlled_x_equals_cnot():
    assert Gate2.controlled(Gate1.x()) == Gate2.cnot()


def test_gate1_matrix_property_round_trips():
    h = Gate1.h()
    m = h.matrix
    assert m.shape == (2, 2)
    assert m.dtype == np.complex128
    h2 = Gate1(m)
    assert h2 == h


def test_gate2_matrix_property_round_trips():
    cnot = Gate2.cnot()
    m = cnot.matrix
    assert m.shape == (4, 4)
    cnot2 = Gate2(m)
    assert cnot2 == cnot


def test_gate1_rejects_wrong_shape():
    with pytest.raises(Exception):
        Gate1(np.eye(3, dtype=np.complex128))


def test_rz_pi_matches_z_up_to_global_phase():
    rz = Gate1.rz(np.pi)
    z = Gate1.z()
    adjusted = Gate1(rz.matrix * 1j)
    assert adjusted.compose(z.adjoint()).is_identity()
