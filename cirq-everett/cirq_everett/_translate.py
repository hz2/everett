"""Translates a `cirq.Circuit` into an `everett_quantum.Circuit`.

Qubit convention: everett treats qubit 0 as the least-significant bit of a
basis-state index. Cirq treats the *last* qubit in a given ordering as the
least-significant bit of a state vector. Mapping cirq's qubits onto everett
indices via a reversed enumeration (`qubit_map`, below) aligns the two: the
amplitude array everett returns then already has the layout cirq expects when
paired with the *original*, unreversed qubit order.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import cirq
import numpy as np
from everett_quantum import Circuit as EverettCircuit
from everett_quantum import Gate1, Gate2

_SINGLE_QUBIT_GATES = {
    cirq.X: "x",
    cirq.Y: "y",
    cirq.Z: "z",
    cirq.H: "h",
    cirq.S: "s",
    cirq.T: "t",
}

_TWO_QUBIT_GATES = {
    cirq.CNOT: "cnot",
    cirq.CZ: "cz",
    cirq.SWAP: "swap",
}

# cirq.rx/ry/rz use global_shift=-0.5, which is exactly the "exp(-i*theta*P/2)"
# convention everett's rx/ry/rz use. Bare XPowGate/YPowGate/ZPowGate (e.g.
# cirq.X**t) default to global_shift=0, a *different* global phase, and fall
# through to the unitary escape hatch below instead.
_ROTATION_GATE_TYPES = {
    cirq.XPowGate: "rx",
    cirq.YPowGate: "ry",
    cirq.ZPowGate: "rz",
}


@dataclasses.dataclass(frozen=True)
class MeasurementInfo:
    """Where one `cirq.measure(...)` operation landed in the everett circuit."""

    key: str
    instance: int
    qubits: tuple[cirq.Qid, ...]
    invert_mask: tuple[bool, ...]
    classical_bits: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class TranslationResult:
    circuit: EverettCircuit
    qubit_order: tuple[cirq.Qid, ...]
    qubit_map: dict[cirq.Qid, int]
    measurements: list[MeasurementInfo]


def translate(
    circuit: cirq.AbstractCircuit,
    qubit_order: cirq.QubitOrderOrList = cirq.QubitOrder.DEFAULT,
) -> TranslationResult:
    """Translates `circuit` into an everett `Circuit` plus the bookkeeping
    needed to interpret its classical register as Cirq measurement results."""
    all_qubits = circuit.all_qubits()
    cirq_order = tuple(cirq.QubitOrder.as_qubit_order(qubit_order).order_for(all_qubits))
    n = len(cirq_order)
    qubit_map = {q: i for i, q in enumerate(reversed(cirq_order))}

    ops = list(circuit.all_operations())
    num_classical = sum(len(op.qubits) for op in ops if isinstance(op.gate, cirq.MeasurementGate))

    ec = EverettCircuit(n, num_classical)
    key_instances: dict[str, int] = {}
    measurements: list[MeasurementInfo] = []
    next_bit = 0

    for op in ops:
        gate = op.gate
        if isinstance(gate, cirq.MeasurementGate):
            key = cirq.measurement_key_name(gate)
            instance = key_instances.get(key, 0)
            key_instances[key] = instance + 1
            bits = tuple(range(next_bit, next_bit + len(op.qubits)))
            next_bit += len(op.qubits)
            for q, b in zip(op.qubits, bits):
                ec.measure(qubit_map[q], b)
            measurements.append(
                MeasurementInfo(key, instance, op.qubits, gate.full_invert_mask(), bits)
            )
        else:
            _translate_unitary_op(ec, op, qubit_map)

    return TranslationResult(ec, cirq_order, qubit_map, measurements)


def _translate_unitary_op(
    ec: EverettCircuit, op: cirq.Operation, qubit_map: dict[cirq.Qid, int]
) -> None:
    gate = op.gate
    qubits = op.qubits
    indices = [qubit_map[q] for q in qubits]

    if len(qubits) == 1 and gate in _SINGLE_QUBIT_GATES:
        getattr(ec, _SINGLE_QUBIT_GATES[gate])(indices[0])
        return
    if len(qubits) == 2 and gate in _TWO_QUBIT_GATES:
        getattr(ec, _TWO_QUBIT_GATES[gate])(indices[0], indices[1])
        return
    if len(qubits) == 1:
        for gate_type, name in _ROTATION_GATE_TYPES.items():
            if isinstance(gate, gate_type) and gate.global_shift == -0.5:
                getattr(ec, name)(indices[0], gate.exponent * np.pi)
                return

    # escape hatch: an exact unitary on 1 or 2 qubits.
    if cirq.has_unitary(op) and len(qubits) <= 2:
        matrix = cirq.unitary(op).astype(np.complex128)
        if len(qubits) == 1:
            ec.gate1(Gate1(matrix), indices[0])
        else:
            ec.gate2(Gate2(matrix), indices[0], indices[1])
        return

    # last resort: break into pieces this function can handle.
    decomposed = _decompose(op)
    if len(decomposed) == 1 and decomposed[0] is op:
        raise ValueError(
            f"cannot translate {op!r} to everett: no unitary on <=2 qubits, "
            "and it does not decompose further"
        )
    for sub_op in decomposed:
        _translate_unitary_op(ec, sub_op, qubit_map)


def _decompose(op: cirq.Operation) -> Sequence[cirq.Operation]:
    def keep(o: cirq.Operation) -> bool:
        return len(o.qubits) <= 2 and cirq.has_unitary(o)

    try:
        return cirq.decompose(op, keep=keep, on_stuck_raise=None)
    except TypeError:
        return [op]
