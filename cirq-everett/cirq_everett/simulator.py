"""A `cirq.Sampler`/`cirq.Simulator` implementation backed by everett."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import cirq
import numpy as np
from everett_quantum import StateVectorBackend

from cirq_everett._translate import translate


class EverettSimulator(
    cirq.SimulatesSamples,
    cirq.SimulatesAmplitudes,
    cirq.SimulatesFinalState[cirq.StateVectorTrialResult],
):
    """Runs `cirq.Circuit`s on everett's Rust statevector backend.

    Example:
        >>> q0, q1 = cirq.LineQubit.range(2)
        >>> circuit = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1))
        >>> result = EverettSimulator().simulate(circuit)
    """

    def __init__(self, seed: cirq.RANDOM_STATE_OR_SEED_LIKE = None):
        self._prng = cirq.value.parse_random_state(seed)

    def _seed(self) -> int:
        # everett seeds are u64, but we only need enough entropy to decorrelate
        # repeated runs; a 31-bit draw matches qsimcirq's own convention.
        return int(self._prng.randint(2**31 - 1))

    def _run(
        self,
        circuit: cirq.AbstractCircuit,
        param_resolver: cirq.ParamResolver,
        repetitions: int,
    ) -> dict[str, np.ndarray]:
        resolved = cirq.resolve_parameters(circuit, param_resolver)
        result = translate(resolved)

        num_qubits_by_key: dict[str, int] = {}
        instance_counts: dict[str, int] = {}
        for m in result.measurements:
            num_qubits_by_key[m.key] = len(m.qubits)
            instance_counts[m.key] = max(instance_counts.get(m.key, 0), m.instance + 1)

        samples = {
            key: np.zeros((repetitions, instance_counts[key], n), dtype=np.uint8)
            for key, n in num_qubits_by_key.items()
        }

        for rep in range(repetitions):
            exec_ = StateVectorBackend.run_seeded(result.circuit, self._seed())
            classical = exec_.classical
            for m in result.measurements:
                bits = np.array([classical[b] for b in m.classical_bits], dtype=np.uint8)
                mask = np.array(m.invert_mask, dtype=np.uint8)
                samples[m.key][rep, m.instance, :] = bits ^ mask

        return samples

    def compute_amplitudes_sweep_iter(
        self,
        program: cirq.AbstractCircuit,
        bitstrings: Sequence[int],
        params: cirq.Sweepable,
        qubit_order: cirq.QubitOrderOrList = cirq.QubitOrder.DEFAULT,
    ) -> Iterator[Sequence[complex]]:
        for resolver in cirq.to_resolvers(params):
            resolved = cirq.resolve_parameters(program, resolver)
            result = translate(resolved, qubit_order)
            if result.measurements:
                raise ValueError(
                    "compute_amplitudes does not support circuits with measurements"
                )
            exec_ = StateVectorBackend.run(result.circuit)
            amps = exec_.state.amplitudes
            yield [complex(amps[b]) for b in bitstrings]

    def simulate_sweep_iter(
        self,
        program: cirq.AbstractCircuit,
        params: cirq.Sweepable,
        qubit_order: cirq.QubitOrderOrList = cirq.QubitOrder.DEFAULT,
        initial_state: Any = None,
    ) -> Iterator[cirq.StateVectorTrialResult]:
        if initial_state is not None:
            raise NotImplementedError(
                "EverettSimulator does not support a custom initial_state"
            )
        for resolver in cirq.to_resolvers(params):
            resolved = cirq.resolve_parameters(program, resolver)
            result = translate(resolved, qubit_order)
            exec_ = StateVectorBackend.run_seeded(result.circuit, self._seed())

            measurements: dict[str, np.ndarray] = {}
            for m in result.measurements:
                bits = np.array([exec_.classical[b] for b in m.classical_bits], dtype=np.uint8)
                mask = np.array(m.invert_mask, dtype=np.uint8)
                measurements[m.key] = (bits ^ mask).reshape(1, -1)

            final_state = cirq.StateVectorSimulationState(
                initial_state=exec_.state.amplitudes,
                qubits=result.qubit_order,
            )
            yield cirq.StateVectorTrialResult(
                params=resolver,
                measurements=measurements,
                final_simulator_state=final_state,
            )
