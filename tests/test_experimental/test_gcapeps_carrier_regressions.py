import numpy as np
import pytest
from numpy.testing import assert_allclose

import quimb.tensor as qtn
from quimb.experimental.gcapeps import (
    CoherentPauliSum,
    CoherentPauliTerm,
    GCAPEPSResourceLimits,
    GCAPEPSState,
    PEPOResourceError,
    QubitPauliWord,
    QuimbPEPSCarrier,
    local_pauli_rotation_matrix,
)


def _fidelity(left, right):
    left = np.asarray(left).reshape(-1)
    right = np.asarray(right).reshape(-1)
    return float(
        abs(np.vdot(left, right)) ** 2
        / (np.vdot(left, left).real * np.vdot(right, right).real)
    )


def _zero_circuit(edges):
    return qtn.CircuitPEPSSimpleUpdate(
        edges=edges,
        max_bond=None,
        cutoff=0.0,
        dtype="complex128",
    )


def test_carrier_rejects_complex64_state_without_casting_it():
    circuit = qtn.CircuitPEPSSimpleUpdate(
        edges=[(0, 1)],
        max_bond=None,
        cutoff=0.0,
        dtype="complex64",
    )

    with pytest.raises(TypeError, match="complex128"):
        QuimbPEPSCarrier(circuit)

    assert all(
        np.asarray(tensor.data).dtype == np.dtype(np.complex64)
        for tensor in circuit._psi
    )


def test_scientific_scalar_inputs_reject_numpy_32_bit_widening_atomically():
    word = QubitPauliWord.from_labels("XI")
    with pytest.raises(TypeError, match="complex128"):
        CoherentPauliTerm(np.complex64(0.25 + 0.5j), word)

    carrier = QuimbPEPSCarrier(_zero_circuit([(0, 1)]))
    before = carrier.state_vector()
    revision_before = carrier.residual_revision
    with pytest.raises(TypeError, match="float64"):
        carrier.apply_pauli_rotation(word, np.float32(0.25))

    assert carrier.residual_revision == revision_before
    assert_allclose(carrier.state_vector(), before, atol=0.0)
    accepted = CoherentPauliTerm(np.complex128(0.25 + 0.5j), word)
    assert accepted.coefficient == complex(0.25, 0.5)
    accepted_real = CoherentPauliTerm(np.float64(0.25), word)
    assert accepted_real.coefficient == complex(0.25, 0.0)


@pytest.mark.parametrize(
    "builder",
    (
        CoherentPauliSum.pauli_rotation,
        local_pauli_rotation_matrix,
    ),
)
def test_public_rotation_builders_reject_f32_and_accept_f64(builder):
    word = QubitPauliWord.from_labels("XI")

    with pytest.raises(TypeError, match="float64"):
        builder(word, np.float32(0.25))

    for angle in (0.25, np.float64(0.25)):
        result = builder(word, angle)
        if isinstance(result, np.ndarray):
            assert result.dtype == np.dtype(np.complex128)
        else:
            assert result.active_term_count == 2


@pytest.mark.gcapeps_clause("corollary1_eq16")
@pytest.mark.gcapeps_clause("corollary2_eq17")
def test_carrier_records_resources_and_accumulates_routed_rank_products():
    carrier = QuimbPEPSCarrier(
        _zero_circuit(((0, 1), (0, 2), (1, 3), (2, 3))),
        resource_limits=GCAPEPSResourceLimits(
            max_routed_rank_product=4,
        ),
    )
    word = QubitPauliWord.from_labels("XIZI")

    first = carrier.apply_pauli_rotation(word, 0.31)
    products_after_first = dict(carrier.routed_rank_products)
    refactor_products_after_first = dict(
        carrier.refactor_operator_schmidt_products
    )
    second = carrier.apply_pauli_rotation(word, -0.17)

    assert first.resource_ledger is not None
    assert first.precision_dtype == "complex128"
    assert first.array_backend == "numpy"
    assert first.gauge_certification == "representation_only"
    assert first.gauge_reconditioned is False
    assert first.gauge_finite is True
    assert first.gauge_conditioning_status == (
        "not_evaluated_representation_only"
    )
    assert first.compression_applied is False
    assert first.smudging_applied is False
    assert first.approximate_contraction_applied is False
    assert first.dense_operator_action.checked
    assert first.dense_operator_action.max_qubits == 10
    assert first.resource_ledger.state_elements_after_total == sum(
        row.state_elements_after for row in first.resource_ledger.site_tensors
    )
    for row in second.edge_bonds:
        assert (
            row.routed_rank_product_before
            == products_after_first[row.site_edge]
        )
        assert row.pepo_rank_factor == (2 if row.routed else 1)
        assert row.refactor_operator_schmidt_factor == 1
        assert (
            row.refactor_operator_schmidt_product_before
            == (refactor_products_after_first[row.site_edge])
        )
        assert row.refactor_operator_schmidt_product_after == 1
        expected = row.routed_rank_product_before * row.pepo_rank_factor
        assert row.routed_rank_product_after == expected
        assert row.total_bond_growth_product_before == (
            row.routed_rank_product_before
        )
        assert row.total_bond_growth_product_after == expected
    assert dict(carrier.refactor_operator_schmidt_products) == {
        edge: 1 for edge, _ in carrier.routed_rank_products
    }
    assert dict(carrier.total_bond_growth_products) == dict(
        carrier.routed_rank_products
    )


def test_carrier_rank_product_guard_refuses_second_update_atomically():
    carrier = QuimbPEPSCarrier(
        _zero_circuit(((0, 1), (0, 2), (1, 3), (2, 3))),
        resource_limits=GCAPEPSResourceLimits(
            max_routed_rank_product=2,
        ),
    )
    word = QubitPauliWord.from_labels("XIZI")
    carrier.apply_pauli_rotation(word, 0.31)
    before = carrier.state_vector()
    revision_before = carrier.residual_revision
    products_before = carrier.routed_rank_products
    refactor_products_before = carrier.refactor_operator_schmidt_products
    total_products_before = carrier.total_bond_growth_products
    gauges_before = carrier.gauge_snapshot()

    with pytest.raises(PEPOResourceError) as caught:
        carrier.apply_pauli_rotation(word, -0.17)

    assert caught.value.metric == "max_routed_rank_product"
    assert carrier.residual_revision == revision_before
    assert carrier.routed_rank_products == products_before
    assert (
        carrier.refactor_operator_schmidt_products == refactor_products_before
    )
    assert carrier.total_bond_growth_products == total_products_before
    assert_allclose(carrier.state_vector(), before, atol=0.0)
    gauges_after = carrier.gauge_snapshot()
    assert set(gauges_after) == set(gauges_before)
    for index, gauge in gauges_before.items():
        assert_allclose(gauges_after[index], gauge, atol=0.0)


def test_split_growth_ledgers_survive_copy_and_measurement_children():
    carrier = QuimbPEPSCarrier(_zero_circuit(((0, 1), (0, 2), (1, 3), (2, 3))))
    carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XIZI"),
        0.31,
    )
    expected_pepo = carrier.routed_rank_products
    expected_refactor = carrier.refactor_operator_schmidt_products
    expected_total = carrier.total_bond_growth_products

    copied = carrier.copy()
    branches = carrier.fork_measure_reset_z(0)

    assert copied.routed_rank_products == expected_pepo
    assert copied.refactor_operator_schmidt_products == expected_refactor
    assert copied.total_bond_growth_products == expected_total
    assert all(branch.carrier is not None for branch in branches)
    for branch in branches:
        assert branch.carrier.routed_rank_products == expected_pepo
        assert (
            branch.carrier.refactor_operator_schmidt_products
            == expected_refactor
        )
        assert branch.carrier.total_bond_growth_products == expected_total


def test_routed_lowering_records_unchecked_semantics_above_dense_ceiling():
    edges = tuple((index, index + 1) for index in range(10))
    carrier = QuimbPEPSCarrier(_zero_circuit(edges))
    word = QubitPauliWord.from_labels("X" + "I" * 9 + "X")

    update = carrier.apply_pauli_rotation(word, 0.17)

    assert update.dense_operator_action.max_qubits == 10
    assert update.dense_operator_action.qubit_count == 11
    assert update.dense_operator_action.checked is False
    assert (
        update.dense_operator_action.status
        == "not_checked_above_exact_small_ceiling"
    )
    assert update.dense_operator_action.maximum_amplitude_error is None


def test_circuit_snapshot_deep_copies_tensor_data_and_cache():
    carrier = QuimbPEPSCarrier(_zero_circuit([(0, 1)]))
    carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XI"),
        0.31,
    )
    owner_before = carrier.state_vector()

    snapshot = carrier.circuit
    for owner_tensor, copied_tensor in zip(
        carrier._circuit._psi.tensors,
        snapshot._psi.tensors,
        strict=True,
    ):
        assert not np.shares_memory(owner_tensor.data, copied_tensor.data)
    assert snapshot._backend_gate_cache == {}

    copied_data = snapshot._psi.tensors[0].data
    copied_data.reshape(-1)[0] += 37.0

    assert_allclose(carrier.state_vector(), owner_before, atol=0.0)


def test_bell_branches_are_independent_and_keep_conditional_data():
    circuit = _zero_circuit([(0, 1)])
    circuit.apply_gates([("H", 0), ("CNOT", 0, 1)])
    carrier = QuimbPEPSCarrier(circuit)
    parent_before = carrier.state_vector()

    branch_0, branch_1 = carrier.fork_measure_reset_z(0)

    assert branch_0.probability + branch_1.probability == pytest.approx(
        1.0,
        abs=1e-14,
    )
    assert branch_0.carrier is not None
    assert branch_1.carrier is not None
    zero_zero = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    zero_one = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.complex128)
    assert _fidelity(
        branch_0.carrier.state_vector(),
        zero_zero,
    ) == pytest.approx(1.0, abs=1e-12)
    assert _fidelity(
        branch_1.carrier.state_vector(),
        zero_one,
    ) == pytest.approx(1.0, abs=1e-12)

    for parent_tensor, child_tensor in zip(
        carrier._circuit._psi.tensors,
        branch_0.carrier._circuit._psi.tensors,
        strict=True,
    ):
        assert not np.shares_memory(parent_tensor.data, child_tensor.data)
    for index in carrier._circuit.gauges:
        assert not np.shares_memory(
            carrier._circuit.gauges[index],
            branch_0.carrier._circuit.gauges[index],
        )

    index = next(iter(branch_0.carrier._circuit.gauges))
    child_gauge = branch_0.carrier._circuit.gauges[index]
    child_gauge.reshape(-1)[0] += 11.0
    assert_allclose(
        carrier.gauge_snapshot()[index],
        circuit.gauges[index],
        atol=0.0,
    )
    assert_allclose(carrier.state_vector(), parent_before, atol=0.0)

    # A second round consumes the surviving data state rather than rebuilding.
    second_0 = branch_0.carrier.fork_measure_reset_z(1)
    second_1 = branch_1.carrier.fork_measure_reset_z(1)
    assert second_0[0].probability == pytest.approx(1.0, abs=1e-14)
    assert second_0[1].carrier is None
    assert second_1[0].carrier is None
    assert second_1[1].probability == pytest.approx(1.0, abs=1e-14)
    assert _fidelity(
        second_1[1].carrier.state_vector(),
        zero_zero,
    ) == pytest.approx(1.0, abs=1e-12)


def test_rare_positive_branch_is_not_cancelled_to_zero():
    tiny_amplitude = 1e-9
    circuit = _zero_circuit([(0, 1)])
    local_state_prep = np.asarray(
        [
            [np.sqrt(1.0 - tiny_amplitude**2), -tiny_amplitude],
            [tiny_amplitude, np.sqrt(1.0 - tiny_amplitude**2)],
        ],
        dtype=np.complex128,
    )
    circuit.apply_gates([(local_state_prep, 0)])
    carrier = QuimbPEPSCarrier(circuit)

    branch_0, branch_1 = carrier.fork_measure_reset_z(0)

    expected = tiny_amplitude**2
    assert branch_1.carrier is not None
    assert branch_1.probability > 0.0
    assert abs(branch_1.probability / expected - 1.0) < 1e-12
    assert branch_0.probability + branch_1.probability == pytest.approx(
        1.0,
        abs=1e-14,
    )


def test_reversed_site_order_controls_dense_audit_axes():
    carrier = QuimbPEPSCarrier(
        _zero_circuit([(10, 20)]),
        site_order=(20, 10),
    )

    carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XI"),
        np.pi,
    )

    logical_one_zero = np.asarray(
        [0.0, 0.0, 1.0, 0.0],
        dtype=np.complex128,
    )
    assert _fidelity(
        carrier.state_vector(),
        logical_one_zero,
    ) == pytest.approx(1.0, abs=1e-12)


def test_unnormalized_parent_uses_raw_mass_then_normalizes_child():
    circuit = _zero_circuit([(0, 1)])
    circuit.apply_gates([("H", 0), (2.0 * np.eye(2), 1)])
    carrier = QuimbPEPSCarrier(circuit)

    branch_0, branch_1 = carrier.fork_measure_reset_z(0)

    for branch in (branch_0, branch_1):
        assert branch.probability == pytest.approx(0.5, abs=1e-12)
        assert branch.evidence.parent_norm_squared == pytest.approx(
            4.0,
            abs=1e-12,
        )
        assert branch.evidence.raw_branch_norm_squared == pytest.approx(
            2.0,
            abs=1e-12,
        )
        assert branch.evidence.normalized_child_norm_squared == pytest.approx(
            1.0,
            abs=1e-12,
        )


class _IdentityFrame:
    def __init__(self, num_qubits, revision=0):
        self.num_qubits = num_qubits
        self.revision = revision
        self.backend_name = "test-identity-frame"

    def copy(self):
        return _IdentityFrame(self.num_qubits, self.revision)

    def apply_clifford(self, operation):
        self.revision += 1

    def pullback_pauli(self, word):
        return word


class _MutatingFailCarrier:
    def __init__(self, num_qubits, mutations=0):
        self.num_qubits = num_qubits
        self.mutations = mutations
        self.backend_name = "test-mutating-failure"
        self.num_gates = 0
        self.max_bond_dimension = 1

    def copy(self):
        return _MutatingFailCarrier(self.num_qubits, self.mutations)

    def apply_pauli_rotation(self, word, angle_radians):
        self.mutations += 1
        self.num_gates += 1
        raise RuntimeError("injected post-mutation failure")


def test_state_router_rejects_float32_before_copy_or_event_mutation():
    state = GCAPEPSState(
        _IdentityFrame(2),
        QuimbPEPSCarrier(_zero_circuit([(0, 1)])),
    )
    before = state.carrier.state_vector()

    with pytest.raises(TypeError, match="float64"):
        state.apply_pauli_rotation(
            QubitPauliWord.from_labels("XI"),
            np.float32(0.2),
        )

    assert state.events == ()
    assert state.carrier.residual_revision == 0
    assert_allclose(state.carrier.state_vector(), before, atol=0.0)


def test_generic_carrier_failure_does_not_commit_candidate():
    state = GCAPEPSState(_IdentityFrame(1), _MutatingFailCarrier(1))

    with pytest.raises(RuntimeError, match="post-mutation"):
        state.apply_pauli_rotation(
            QubitPauliWord.from_labels("X"),
            0.2,
        )

    assert state.carrier.mutations == 0
    assert state.carrier.num_gates == 0
    assert state.events == ()
