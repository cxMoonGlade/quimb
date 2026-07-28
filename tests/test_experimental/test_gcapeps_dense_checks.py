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


def _zero_circuit():
    return qtn.CircuitPEPSSimpleUpdate(
        edges=[(0, 1)],
        max_bond=None,
        cutoff=0.0,
        dtype="complex128",
    )


def test_stim_pullback_keeps_y_sign():
    frame = StimCliffordFrame(1)
    frame.apply_clifford(stim.Circuit("S 0"))

    pulled = frame.pullback_pauli(QubitPauliWord.from_labels("X"))

    assert pulled == QubitPauliWord.from_labels("Y", phase=-1.0)


def test_adjacent_signed_two_site_rotation_matches_independent_dense():
    theta = 0.29
    circuit = _zero_circuit()
    circuit.apply_gates([("H", 0)])
    carrier = QuimbPEPSCarrier(circuit)
    before = carrier.state_vector()

    update = carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XY", phase=-1.0),
        theta,
    )

    X = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Y = np.asarray([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    expected = (
        np.cos(theta / 2) * np.eye(4)
        + 1.0j * np.sin(theta / 2) * np.kron(X, Y)
    ) @ before

    assert _fidelity(carrier.state_vector(), expected) == pytest.approx(
        1.0,
        abs=1e-12,
    )
    assert update.strategy == "exact_tree_routed_coherent_pepo"
    assert update.support == (0, 1)
    assert update.routing_tree_edges == ((0, 1),)
    assert update.residual_revision_after == 1


def test_round_cursor_reuses_frame_and_peps_state():
    state = GCAPEPSState(
        StimCliffordFrame(2),
        QuimbPEPSCarrier(_zero_circuit()),
    )
    state.apply_clifford(stim.Circuit("H 0"))
    residual_before = state.carrier.state_vector()
    revision_before = state.frame.revision

    assert state.advance_round() == 1
    event = state.apply_pauli_rotation(
        QubitPauliWord.from_labels("ZI"),
        0.17,
    )

    assert event.round_index == 1
    assert event.frame_revision_before == revision_before
    assert event.peps_gate_count_before == 0
    assert _fidelity(residual_before, state.carrier.state_vector()) < 1.0
