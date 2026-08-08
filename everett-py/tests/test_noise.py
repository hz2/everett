import numpy as np
import pytest

from everett_quantum import Channel, NoiseModel


def kraus_complete(ops):
    # sum_k K_k^dagger K_k == I, the trace-preservation condition.
    total = np.zeros((2, 2), dtype=np.complex128)
    for k in ops:
        total += k.conj().T @ k
    return np.allclose(total, np.eye(2), atol=1e-10)


@pytest.mark.parametrize("p", [0.0, 0.01, 0.1, 0.3, 0.75])
def test_depolarizing_kraus_complete(p):
    assert kraus_complete(Channel.depolarizing(p).kraus_ops())


@pytest.mark.parametrize("gamma", [0.0, 0.05, 0.5, 1.0])
def test_amplitude_damping_kraus_complete(gamma):
    assert kraus_complete(Channel.amplitude_damping(gamma).kraus_ops())


@pytest.mark.parametrize("lam", [0.0, 0.1, 0.9, 1.0])
def test_phase_damping_kraus_complete(lam):
    assert kraus_complete(Channel.phase_damping(lam).kraus_ops())


@pytest.mark.parametrize("p", [0.0, 0.2, 0.5, 1.0])
def test_bit_flip_kraus_complete(p):
    assert kraus_complete(Channel.bit_flip(p).kraus_ops())


@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
def test_dephasing_kraus_complete(p):
    assert kraus_complete(Channel.dephasing(p).kraus_ops())


def test_custom_channel_from_kraus_operators():
    k0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    k1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    ch = Channel.custom([k0, k1])
    ops = ch.kraus_ops()
    assert len(ops) == 2
    assert kraus_complete(ops)


def test_ideal_noise_model_has_no_channels():
    n = NoiseModel.ideal()
    assert n.after_1q is None
    assert n.after_2q is None
    assert n.readout_error == 0.0


def test_uniform_depolarizing_sets_both_channels():
    n = NoiseModel.uniform_depolarizing(0.02)
    assert n.after_1q is not None
    assert n.after_2q is not None


def test_noise_model_fields_are_settable():
    n = NoiseModel()
    assert n.readout_error == 0.0
    n.readout_error = 0.1
    n.after_1q = Channel.bit_flip(0.05)
    assert n.readout_error == 0.1
    assert n.after_1q is not None
