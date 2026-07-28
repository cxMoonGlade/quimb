import numpy as np
import pytest
import stim

import quimb.tensor as qtn

from quimb.experimental.gcapeps import (
    GCAPEPSState,
    QubitPauliWord,
    QuimbPEPSCarrier,
    StimCliffordFrame,
)


def _fidelity(left, right):
    left = np.asarray(left).reshape(-1)
    right = np.asarray(right).reshape(-1)
    return float(
        abs(np.vdot(left, right)) ** 2
        / (np.vdot(left, left).real * np.vdot(right, right).real)
    )


def test_negative_y_pullback_matches_full_physical_rotation():
    theta = 0.43
    circuit = qtn.CircuitPEPSSimpleUpdate(
        edges=[(0, 1)],
        max_bond=None,
        cutoff=0.0,
        dtype="complex128",
    )
    state = GCAPEPSState(
        StimCliffordFrame(2),
        QuimbPEPSCarrier(circuit),
    )
    state.apply_clifford(stim.Circuit("S 0"))

    event = state.apply_pauli_rotation(
        QubitPauliWord.from_labels("XI"),
        theta,
    )

    residual = state.carrier.state_vector()
    frame = np.asarray(
        state.frame.as_stim_tableau().to_unitary_matrix(endian="big"),
        dtype=np.complex128,
    )
    got = frame @ residual

    zero = np.asarray([1.0, 0.0], dtype=np.complex128)
    X = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    physical_rx = (
        np.cos(theta / 2) * np.eye(2)
        - 1.0j * np.sin(theta / 2) * X
    )
    expected = np.kron(physical_rx @ zero, zero)

    assert event.pulled_back_pauli == "-YI"
    assert _fidelity(got, expected) == pytest.approx(1.0, abs=1e-12)
