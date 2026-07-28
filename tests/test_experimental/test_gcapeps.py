import numpy as np
import pytest
import stim
from numpy.testing import assert_allclose

import quimb.tensor as qtn

from quimb.experimental.gcapeps import (
    FrameBackendUnavailable,
    GCAPEPSState,
    QubitPauliWord,
    QuimbPEPSCarrier,
    SdimCliffordFrame,
    StimCliffordFrame,
    local_pauli_rotation_matrix,
    sdim_backend_status,
)


def _fidelity(left, right):
    left = np.asarray(left).reshape(-1)
    right = np.asarray(right).reshape(-1)
    numerator = abs(np.vdot(left, right)) ** 2
    denominator = np.vdot(left, left).real * np.vdot(right, right).real
    return float(numerator / denominator)


def _zero_circuit(edges):
    return qtn.CircuitPEPSSimpleUpdate(
        edges=edges,
        max_bond=None,
        cutoff=0.0,
        dtype="complex128",
    )


class TestPauliAndFrame:
    def test_signed_rotation_matrix_is_one_coherent_operator(self):
        word = QubitPauliWord.from_labels("X", phase=-1.0)
        theta = 0.37
        got = local_pauli_rotation_matrix(word, theta)
        X = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        expected = (
            np.cos(theta / 2) * np.eye(2)
            + 1.0j * np.sin(theta / 2) * X
        )
        assert_allclose(got, expected, atol=1e-14)
        assert_allclose(got.conj().T @ got, np.eye(2), atol=1e-14)

    def test_stim_frame_left_composition_and_signed_pullback(self):
        frame = StimCliffordFrame(2)
        frame.apply_clifford(stim.Circuit("H 0\nCX 0 1"))

        pulled = frame.pullback_pauli(QubitPauliWord.from_labels("IZ"))

        # C = CX H_0, hence C^dagger Z_1 C = X_0 Z_1.
        assert pulled == QubitPauliWord.from_labels("XZ")
        assert frame.revision == 1

    def test_stim_frame_rejects_instruments_atomically(self):
        frame = StimCliffordFrame(1)
        before = frame.as_stim_tableau()

        with pytest.raises(ValueError):
            frame.apply_clifford(stim.Circuit("M 0"))

        assert frame.as_stim_tableau() == before
        assert frame.revision == 0

    def test_sdim_is_explicit_and_fail_closed(self):
        status = sdim_backend_status()
        if status.available:
            frame = SdimCliffordFrame(1)
            frame.apply_clifford(stim.Circuit("H 0"))
            assert frame.pullback_pauli(
                QubitPauliWord.from_labels("Z")
            ) == QubitPauliWord.from_labels("X")
        else:
            with pytest.raises(FrameBackendUnavailable):
                SdimCliffordFrame(1)


class TestFrameAwareRouting:
    def test_clifford_route_does_not_touch_peps(self):
        carrier = QuimbPEPSCarrier(_zero_circuit([(0, 1)]))
        state = GCAPEPSState(StimCliffordFrame(2), carrier)
        before = state.carrier.state_vector()
        before_gauges = state.carrier.gauge_snapshot()

        event = state.apply_clifford(stim.Circuit("H 0\nCX 0 1"))

        after = state.carrier
        assert_allclose(after.state_vector(), before, atol=0.0)
        assert set(after.gauge_snapshot()) == set(before_gauges)
        for index, value in before_gauges.items():
            assert_allclose(after.gauge_snapshot()[index], value, atol=0.0)
        assert event.peps_gate_count_before == event.peps_gate_count_after == 0
        assert event.max_bond_before == event.max_bond_after == 1
        assert event.frame_revision_after == event.frame_revision_before + 1

    def test_pulled_nonclifford_rotation_matches_dense_physical_state(self):
        theta = 0.41
        carrier = QuimbPEPSCarrier(_zero_circuit([(0, 1)]))
        state = GCAPEPSState(StimCliffordFrame(2), carrier)
        state.apply_clifford(stim.Circuit("H 0"))

        event = state.apply_pauli_rotation(
            QubitPauliWord.from_labels("ZI"),
            theta,
        )

        residual = state.carrier.state_vector()
        frame_u = np.asarray(
            state.frame.as_stim_tableau().to_unitary_matrix(endian="big"),
            dtype=np.complex128,
        )
        got = frame_u @ residual

        zero = np.asarray([1.0, 0.0], dtype=np.complex128)
        H = (
            np.asarray([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
            / np.sqrt(2.0)
        )
        RZ = np.diag(
            [
                np.exp(-0.5j * theta),
                np.exp(0.5j * theta),
            ]
        )
        expected = np.kron(RZ @ H @ zero, zero)

        assert _fidelity(got, expected) == pytest.approx(1.0, abs=1e-12)
        assert event.physical_pauli == "+ZI"
        assert event.pulled_back_pauli == "+XI"
        assert event.peps_gate_count_after - event.peps_gate_count_before == 1
        assert event.residual_update.strategy == "one_site_coherent_dense"

    def test_disconnected_support_uses_exact_tree_route(self):
        carrier = QuimbPEPSCarrier(_zero_circuit([(0, 1), (1, 2)]))
        state = GCAPEPSState(StimCliffordFrame(3), carrier)
        before = state.carrier.state_vector()

        event = state.apply_pauli_rotation(
            QubitPauliWord.from_labels("XIX"),
            0.2,
        )

        X = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        identity = np.eye(2, dtype=np.complex128)
        body = np.kron(np.kron(X, identity), X)
        expected = (
            np.cos(0.1) * np.eye(8)
            - 1.0j * np.sin(0.1) * body
        ) @ before
        assert_allclose(state.carrier.state_vector(), expected, atol=1e-12)
        assert state.carrier.num_gates == 0
        assert event.residual_update.routing_tree_edges == ((0, 1), (1, 2))
        assert all(edge.routed for edge in event.residual_update.edge_bonds)


class TestLocalMeasureResetCarrier:
    def test_zero_state_has_one_structural_zero_branch(self):
        carrier = QuimbPEPSCarrier(_zero_circuit([(0, 1)]))

        branch_0, branch_1 = carrier.fork_measure_reset_z(0)

        assert branch_0.probability == pytest.approx(1.0, abs=1e-14)
        assert branch_0.carrier is not None
        assert branch_1.probability == 0.0
        assert branch_1.carrier is None
        assert branch_1.evidence is None

    def test_plus_state_branches_reset_and_continue(self):
        circuit = _zero_circuit([(0, 1)])
        circuit.apply_gates([("H", 0)])
        carrier = QuimbPEPSCarrier(circuit)
        parent_before = carrier.state_vector()

        branch_0, branch_1 = carrier.fork_measure_reset_z(0)

        zero_two = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        for branch in (branch_0, branch_1):
            assert branch.probability == pytest.approx(0.5, abs=1e-12)
            assert branch.carrier is not None
            assert branch.evidence.probability_method == "full_overlap_exact"
            assert branch.evidence.normalized_child_norm_squared == (
                pytest.approx(1.0, abs=1e-10)
            )
            assert _fidelity(
                branch.carrier.state_vector(),
                zero_two,
            ) == pytest.approx(1.0, abs=1e-12)

        # The parent stays |+0>.
        assert_allclose(carrier.state_vector(), parent_before, atol=0.0)

        # A surviving child remains a live PEPS carrier for the next round.
        branch_0.carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("XI"),
            np.pi,
        )
        one_zero = np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.complex128)
        assert _fidelity(
            branch_0.carrier.state_vector(),
            one_zero,
        ) == pytest.approx(1.0, abs=1e-12)
        assert_allclose(branch_1.carrier.state_vector(), zero_two, atol=1e-12)

    def test_branch_gauges_and_parent_are_independent(self):
        circuit = _zero_circuit([(0, 1)])
        circuit.apply_gates([("H", 0), ("CNOT", 0, 1)])
        carrier = QuimbPEPSCarrier(circuit)
        parent_vector = carrier.state_vector()
        parent_gauges = carrier.gauge_snapshot()

        branch_0, branch_1 = carrier.fork_measure_reset_z(0)

        assert branch_0.carrier is not None
        assert branch_1.carrier is not None
        for branch in (branch_0, branch_1):
            gauges = branch.carrier.gauge_snapshot()
            assert set(gauges) == set(parent_gauges)
            for index, value in parent_gauges.items():
                assert_allclose(gauges[index], value, atol=0.0)

        branch_0.carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("ZZ"),
            0.23,
        )

        assert_allclose(carrier.state_vector(), parent_vector, atol=0.0)
        current_parent_gauges = carrier.gauge_snapshot()
        for index, value in parent_gauges.items():
            assert_allclose(current_parent_gauges[index], value, atol=0.0)
        assert branch_1.carrier.num_gates == branch_0.carrier.num_gates
        assert (
            branch_1.carrier.residual_revision
            != branch_0.carrier.residual_revision
        )
