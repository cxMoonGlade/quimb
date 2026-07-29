from dataclasses import replace

import numpy as np
import pytest
import stim
from numpy.testing import assert_allclose

import quimb.experimental.gcapeps.carrier as carrier_module
import quimb.experimental.gcapeps.pepo as pepo_module
import quimb.tensor as qtn
from quimb.experimental.gcapeps import (
    COMPLEX128_BYTES_PER_ELEMENT,
    CarrierStateError,
    CoherentPauliSum,
    CoherentPauliTerm,
    GCAPEPSResourceLimits,
    GCAPEPSState,
    PEPOResourceError,
    QubitPauliWord,
    QuimbPEPSCarrier,
    RoutingError,
    StimCliffordFrame,
    StructuralZeroOperator,
    build_global_direct_sum_reference,
    deterministic_routing_tree,
)
from quimb.experimental.gcapeps.pepo import (
    lower_pauli_sum_into_raw_peps,
    validate_lowering_against_peps,
)

SQUARE_EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
)
RECTANGLE_EDGES = (
    (0, 1),
    (1, 2),
    (3, 4),
    (4, 5),
    (0, 3),
    (1, 4),
    (2, 5),
)
FOUR_SITE_ROUTING_EDGES = (
    (0, 1),
    (0, 2),
    (2, 3),
)


def _circuit(edges):
    return qtn.CircuitPEPSSimpleUpdate(
        edges=edges,
        max_bond=None,
        cutoff=0.0,
        dtype="complex128",
    )


def _operator(terms):
    return CoherentPauliSum(
        tuple(
            CoherentPauliTerm(
                coefficient,
                QubitPauliWord.from_labels(labels, phase=phase),
            )
            for coefficient, labels, phase in terms
        )
    )


def _independent_pauli_sum_action(terms, state):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    num_qubits = len(terms[0][1])
    out = np.zeros_like(state)
    for source, amplitude in enumerate(state):
        for coefficient, labels, phase in terms:
            target = source
            factor = complex(coefficient) * complex(phase)
            for qubit, label in enumerate(labels):
                mask = 1 << (num_qubits - 1 - qubit)
                bit = bool(source & mask)
                if label == "X":
                    target ^= mask
                elif label == "Y":
                    target ^= mask
                    factor *= -1.0j if bit else 1.0j
                elif label == "Z" and bit:
                    factor *= -1.0
            out[target] += factor * amplitude
    return out


def _full_basis_operator_reconstruction(*, edges, terms):
    num_qubits = len(terms[0][1])
    dimension = 1 << num_qubits
    implemented_columns = []
    reference_columns = []
    updates = []
    operator = _operator(terms)

    for basis_index in range(dimension):
        circuit = _circuit(edges)
        basis_state = np.zeros(dimension, dtype=np.complex128)
        basis_state[basis_index] = 1.0
        for qubit in range(num_qubits):
            if basis_index & (1 << (num_qubits - 1 - qubit)):
                circuit.apply_gate("X", qubit)

        carrier = QuimbPEPSCarrier(circuit)
        updates.append(carrier.apply_coherent_pauli_sum(operator))
        implemented_columns.append(carrier.state_vector())
        reference_columns.append(
            _independent_pauli_sum_action(terms, basis_state)
        )

    return (
        operator,
        tuple(updates),
        np.column_stack(implemented_columns),
        np.column_stack(reference_columns),
    )


def _edge_rows(update):
    return {frozenset(row.site_edge): row for row in update.edge_bonds}


def _apply_one_site(state, matrix, qubit, num_qubits):
    dense = np.asarray([[1.0 + 0.0j]], dtype=np.complex128)
    identity = np.eye(2, dtype=np.complex128)
    for current in range(num_qubits):
        dense = np.kron(dense, matrix if current == qubit else identity)
    return dense @ state


def _apply_cnot(state, control, target, num_qubits):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    out = np.zeros_like(state)
    control_mask = 1 << (num_qubits - 1 - control)
    target_mask = 1 << (num_qubits - 1 - target)
    for source, amplitude in enumerate(state):
        destination = source
        if source & control_mask:
            destination ^= target_mask
        out[destination] += amplitude
    return out


def _raw_peps_vector(psi, gauges, site_order):
    state = psi.copy(deep=True)
    state.gauge_simple_insert(gauges)
    physical = tuple(state.site_ind(site) for site in site_order)
    return np.asarray(
        state.to_dense(
            physical,
            to_qarray=False,
            to_ket=False,
            optimize="auto-hq",
        )
    ).reshape(-1)


@pytest.mark.gcapeps_full_basis_clause("lemma3_operator_equality")
@pytest.mark.gcapeps_clause("lemma3_operator_equality")
def test_exact_small_basis_reconstruction_matches_independent_pauli_action():
    terms = (
        (0.8 + 0.1j, "II", 1.0),
        (0.2 - 0.05j, "XI", 1.0),
        (-0.17j, "YZ", 1.0),
    )
    operator, updates, implemented, reference = (
        _full_basis_operator_reconstruction(
            edges=((0, 1),),
            terms=terms,
        )
    )

    assert operator.dependence_set == (0, 1)
    assert all(update.routing_vertices == (0, 1) for update in updates)
    assert all(update.routing_tree_edges == ((0, 1),) for update in updates)
    assert_allclose(implemented, reference, rtol=0.0, atol=2e-12)


@pytest.mark.gcapeps_full_basis_clause("lemma3_operator_equality")
@pytest.mark.gcapeps_full_basis_clause("lemma3_repair1_routing_common_factor")
@pytest.mark.gcapeps_full_basis_clause("lemma3_repair2")
@pytest.mark.gcapeps_clause("lemma3_operator_equality")
@pytest.mark.gcapeps_clause("lemma3_repair1")
@pytest.mark.gcapeps_clause("lemma3_repair2")
def test_full_basis_covers_common_routing_factor_and_root_copy():
    terms = (
        (0.73 + 0.04j, "IIXI", 1.0),
        (-0.19j, "ZXXY", 1.0),
    )
    operator, updates, implemented, reference = (
        _full_basis_operator_reconstruction(
            edges=FOUR_SITE_ROUTING_EDGES,
            terms=terms,
        )
    )

    assert operator.dependence_set == (0, 1, 3)
    assert {term.word.codes[2] for term in operator.canonical_terms} == {1}
    for update in updates:
        assert update.routing_root == 0
        assert update.routing_vertices == (0, 1, 2, 3)
        assert update.routing_tree_edges == FOUR_SITE_ROUTING_EDGES
        assert sum(0 in edge for edge in update.routing_tree_edges) == 2
        assert 2 not in update.dependence_set
        assert 2 in update.routing_vertices
    assert_allclose(implemented, reference, rtol=0.0, atol=2e-12)


@pytest.mark.gcapeps_full_basis_clause("lemma3_operator_equality")
@pytest.mark.gcapeps_full_basis_clause(
    "lemma3_repair1_outside_tree_common_factor"
)
@pytest.mark.gcapeps_full_basis_clause("lemma3_repair3")
@pytest.mark.gcapeps_clause("lemma3_operator_equality")
@pytest.mark.gcapeps_clause("lemma3_repair1")
@pytest.mark.gcapeps_clause("lemma3_repair3")
def test_full_basis_covers_outside_factors_and_single_root():
    terms = (
        (0.67 + 0.03j, "IXYZ", 1.0),
        (-0.21j, "ZXYZ", 1.0),
    )
    operator, updates, implemented, reference = (
        _full_basis_operator_reconstruction(
            edges=FOUR_SITE_ROUTING_EDGES,
            terms=terms,
        )
    )

    assert operator.dependence_set == (0,)
    assert tuple(
        {term.word.codes[qubit] for term in operator.canonical_terms}
        for qubit in (1, 2, 3)
    ) == ({1}, {2}, {3})
    for update in updates:
        assert update.routing_root == 0
        assert update.routing_vertices == (0,)
        assert update.routing_tree_edges == ()
        assert all(qubit not in update.routing_vertices for qubit in (1, 2, 3))
    assert_allclose(implemented, reference, rtol=0.0, atol=2e-12)


@pytest.mark.gcapeps_clause("lemma3_rank1")
@pytest.mark.gcapeps_clause("lemma3_repair3")
def test_identity_scalar_keeps_every_bond_and_preserves_norm_change():
    circuit = _circuit(SQUARE_EDGES)
    circuit.apply_gates([("H", 0), ("CNOT", 0, 1)])
    carrier = QuimbPEPSCarrier(circuit)
    before = carrier.state_vector()
    terms = ((0.25 - 0.75j, "IIII", 1.0),)

    update = carrier.apply_coherent_pauli_sum(_operator(terms))

    assert_allclose(
        carrier.state_vector(),
        (0.25 - 0.75j) * before,
        atol=1e-12,
    )
    assert update.active_term_count == 1
    assert update.dependence_set == ()
    assert update.routing_tree_edges == ()
    assert update.nonzero_validation == "full_overlap_exact"
    assert update.contraction_optimize == "auto-hq"
    assert update.candidate_norm_squared is not None
    assert update.dense_operator_action.checked
    assert (
        update.dense_operator_action.status
        == "passed_exact_small_dense_operator_action"
    )
    assert (
        update.dense_operator_action.maximum_amplitude_error
        <= update.dense_operator_action.allowed_maximum_amplitude_error
    )
    assert all(
        row.state_bond_after == row.state_bond_before
        for row in update.edge_bonds
    )


@pytest.mark.gcapeps_clause("lemma3_tree_validity")
@pytest.mark.gcapeps_clause("lemma3_repair1")
def test_common_nonidentity_factor_survives_identity_routing_vertices():
    carrier = QuimbPEPSCarrier(_circuit(RECTANGLE_EDGES))
    before = carrier.state_vector()
    terms = (
        (0.61 + 0.03j, "IXIIII", 1.0),
        (-0.27j, "XXIIIZ", 1.0),
    )

    update = carrier.apply_coherent_pauli_sum(_operator(terms))

    assert_allclose(
        carrier.state_vector(),
        _independent_pauli_sum_action(terms, before),
        atol=1e-12,
    )
    assert update.support == (0, 1, 5)
    assert update.dependence_set == (0, 5)
    assert update.routing_tree_edges == ((0, 1), (1, 2), (2, 5))
    rows = _edge_rows(update)
    for edge in update.routing_tree_edges:
        row = rows[frozenset(edge)]
        assert row.routed
        assert row.state_bond_after == 2 * row.state_bond_before
    for edge, row in rows.items():
        if edge not in {frozenset(x) for x in update.routing_tree_edges}:
            assert not row.routed
            assert row.state_bond_after == row.state_bond_before


@pytest.mark.gcapeps_clause("lemma3_repair2")
@pytest.mark.gcapeps_clause("lemma3_eq9")
@pytest.mark.gcapeps_clause("lemma4_eq11")
@pytest.mark.gcapeps_clause("theorem1_eq13")
def test_three_term_plaquette_grows_only_a_spanning_tree():
    circuit = _circuit(SQUARE_EDGES)
    circuit.apply_gates(
        [
            ("H", 0),
            ("H", 2),
            ("CNOT", 0, 1),
            ("CNOT", 2, 3),
        ]
    )
    carrier = QuimbPEPSCarrier(circuit)
    before = carrier.state_vector()
    terms = (
        (0.33 - 0.1j, "IIII", 1.0),
        (-0.2j, "XIZY", 1.0),
        (0.17 + 0.05j, "ZYXI", -1.0),
    )

    update = carrier.apply_coherent_pauli_sum(_operator(terms))

    assert_allclose(
        carrier.state_vector(),
        _independent_pauli_sum_action(terms, before),
        atol=2e-12,
    )
    assert update.active_term_count == 3
    assert update.routing_tree_edges == ((0, 1), (0, 2), (1, 3))
    rows = _edge_rows(update)
    off_tree = rows[frozenset((2, 3))]
    assert not off_tree.routed
    assert off_tree.state_bond_after == off_tree.state_bond_before
    for edge in update.routing_tree_edges:
        row = rows[frozenset(edge)]
        assert row.state_bond_after == 3 * row.state_bond_before
        assert row.pepo_rank_factor == 3
        assert row.refactor_operator_schmidt_factor == 1


def test_debug_global_sum_matches_state_but_grows_every_graph_edge():
    circuit = _circuit(SQUARE_EDGES)
    circuit.apply_gates([("H", 0), ("CNOT", 0, 1)])
    carrier = QuimbPEPSCarrier(circuit)
    operator = _operator(
        (
            (0.7, "IIII", 1.0),
            (0.2j, "XIZI", 1.0),
        )
    )
    absorbed_parent = carrier.circuit.psi
    before_dimensions = {
        frozenset(edge): int(absorbed_parent.bond_size(*edge))
        for edge in SQUARE_EDGES
    }

    reference = build_global_direct_sum_reference(
        absorbed_psi=absorbed_parent,
        operator=operator,
        site_order=carrier.site_order,
    )
    update = carrier.apply_coherent_pauli_sum(operator)

    assert_allclose(
        carrier.state_vector(),
        reference.state_vector(site_order=carrier.site_order),
        atol=2e-12,
    )
    for edge, dimension in reference.edge_dimensions:
        assert dimension == 2 * before_dimensions[frozenset(edge)]
    rows = _edge_rows(update)
    reference_dimensions = dict(reference.edge_dimensions)
    assert any(
        (not row.routed)
        and row.state_bond_after < reference_dimensions[row.site_edge]
        for row in rows.values()
    )


def test_tiny_nonzero_term_is_not_reclassified_as_structural_zero():
    carrier = QuimbPEPSCarrier(_circuit(RECTANGLE_EDGES))
    terms = (
        (1.0, "IIIIII", 1.0),
        (1e-18j, "XIIIIZ", 1.0),
    )

    update = carrier.apply_coherent_pauli_sum(_operator(terms))

    assert update.active_term_count == 2
    assert update.routing_tree_edges == ((0, 1), (1, 2), (2, 5))
    for row in update.edge_bonds:
        expected = 2 if row.routed else 1
        assert row.operator_bond == expected


def test_dense_operator_action_tolerance_handles_near_zero_cancellation():
    a = 0.312345678901234 + 0.234567890123456j
    b = np.sqrt(1.0 - abs(a) ** 2) * np.exp(0.73123456789j)
    unitary = np.asarray(
        [[a, -np.conj(b)], [b, np.conj(a)]],
        dtype=np.complex128,
    )
    circuit = _circuit(((0, 1),))
    circuit.apply_gate(qtn.Gate.from_raw(unitary, qubits=[0]))
    orthogonal = np.asarray([-np.conj(b), np.conj(a)])
    projector = np.outer(orthogonal, np.conj(orthogonal))
    terms = (
        (
            complex((projector[0, 0] + projector[1, 1]) / 2 + 1e-16),
            "II",
            1.0,
        ),
        (complex((projector[0, 1] + projector[1, 0]) / 2), "XI", 1.0),
        (
            complex((projector[1, 0] - projector[0, 1]) / (2.0j)),
            "YI",
            1.0,
        ),
        (complex((projector[0, 0] - projector[1, 1]) / 2), "ZI", 1.0),
    )
    carrier = QuimbPEPSCarrier(circuit)

    update = carrier.apply_coherent_pauli_sum(_operator(terms))

    evidence = update.dense_operator_action
    assert evidence.checked
    assert evidence.independence_class == "same_ir_not_an_independent_oracle"
    assert evidence.coefficient_l1_norm > 0.0
    assert evidence.maximum_amplitude_backward_scale > (
        evidence.maximum_amplitude_error
    )
    assert evidence.maximum_amplitude_error <= (
        evidence.allowed_maximum_amplitude_error
    )


def test_exact_duplicate_cancellation_fails_before_parent_mutation():
    carrier = QuimbPEPSCarrier(_circuit(SQUARE_EDGES))
    before = carrier.state_vector()
    gauges_before = carrier.gauge_snapshot()
    revision_before = carrier.residual_revision
    operator = _operator(
        (
            (0.5 + 0.25j, "XIII", 1.0),
            (0.5 + 0.25j, "XIII", -1.0),
        )
    )

    with pytest.raises(StructuralZeroOperator):
        carrier.apply_coherent_pauli_sum(operator)

    assert_allclose(carrier.state_vector(), before, atol=0.0)
    assert carrier.residual_revision == revision_before
    gauges_after = carrier.gauge_snapshot()
    assert set(gauges_after) == set(gauges_before)
    for index, gauge in gauges_before.items():
        assert_allclose(gauges_after[index], gauge, atol=0.0)


def test_duplicate_collection_preserves_tiny_residual_independent_of_order():
    first = _operator(
        (
            (1.0, "X", 1.0),
            (1e-18, "X", 1.0),
            (-1.0, "X", 1.0),
        )
    )
    second = _operator(
        (
            (1.0, "X", 1.0),
            (-1.0, "X", 1.0),
            (1e-18, "X", 1.0),
        )
    )

    assert first.active_term_count == 1
    assert second.active_term_count == 1
    assert first.canonical_terms[0].coefficient == 1e-18
    assert second.canonical_terms[0].coefficient == 1e-18


def test_state_annihilation_fails_without_committing_carrier_or_event():
    state = GCAPEPSState(
        StimCliffordFrame(4),
        QuimbPEPSCarrier(_circuit(SQUARE_EDGES)),
    )
    before = state.carrier.state_vector()
    operator = _operator(
        (
            (1.0, "IIII", 1.0),
            (-1.0, "ZIII", 1.0),
        )
    )

    with pytest.raises(CarrierStateError, match="annihilates"):
        state.apply_coherent_pauli_sum(operator)

    assert_allclose(state.carrier.state_vector(), before, atol=0.0)
    assert state.carrier.residual_revision == 0
    assert state.events == ()


def test_disconnected_graph_route_failure_is_atomic():
    edges = ((0, 1), (2, 3))
    carrier = QuimbPEPSCarrier(_circuit(edges))
    before = carrier.state_vector()
    terms = (
        (0.7, "IIII", 1.0),
        (0.2j, "XIIZ", 1.0),
    )

    with pytest.raises(RoutingError, match="connected graph component"):
        carrier.apply_coherent_pauli_sum(_operator(terms))

    assert_allclose(carrier.state_vector(), before, atol=0.0)
    assert carrier.residual_revision == 0
    assert carrier.num_gates == 0


def test_unknown_terminal_has_a_domain_error_and_edge_order_is_irrelevant():
    with pytest.raises(RoutingError, match="terminal"):
        deterministic_routing_tree(
            sites=(0, 1),
            graph_edges=((0, 1),),
            terminals=(2,),
        )

    forward = deterministic_routing_tree(
        sites=tuple(range(6)),
        graph_edges=RECTANGLE_EDGES,
        terminals=(0, 5),
    )
    reverse = deterministic_routing_tree(
        sites=tuple(range(6)),
        graph_edges=tuple(reversed(RECTANGLE_EDGES)),
        terminals=(5, 0),
    )
    assert reverse == forward


def test_local_copy_tensor_resource_guard_fires_before_mutation():
    circuit = _circuit(SQUARE_EDGES)
    before = _raw_peps_vector(circuit._psi, circuit.gauges, circuit.sites)
    operator = _operator(
        (
            (0.5, "IIII", 1.0),
            (0.25j, "XXXX", 1.0),
        )
    )

    with pytest.raises(PEPOResourceError, match="element guard"):
        lower_pauli_sum_into_raw_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
            operator=operator,
            site_order=circuit.sites,
            graph_edges=circuit.edges,
            max_local_operator_elements=15,
        )

    assert_allclose(
        _raw_peps_vector(circuit._psi, circuit.gauges, circuit.sites),
        before,
        atol=0.0,
    )


def test_global_bond_growth_mutant_is_dense_correct_but_rejected(
    monkeypatch,
):
    real_lower = carrier_module.lower_pauli_sum_into_raw_peps
    captured = {}

    def corrupt_lowering(**kwargs):
        lowering = real_lower(**kwargs)
        psi = kwargs["psi"]
        gauges = kwargs["gauges"]
        before = _raw_peps_vector(psi, gauges, kwargs["site_order"])
        off_tree = next(row for row in lowering.edge_bonds if not row.routed)
        bond = off_tree.bond_index
        old_size = int(psi.ind_size(bond))
        psi.expand_bond_dimension_(
            2 * old_size,
            inds_to_expand=(bond,),
            mode="zeros",
        )
        if bond in gauges:
            gauges[bond] = np.pad(
                gauges[bond],
                (0, old_size),
                constant_values=1.0,
            )
        after = _raw_peps_vector(psi, gauges, kwargs["site_order"])
        captured["dense_error"] = float(np.max(np.abs(after - before)))
        return lowering

    monkeypatch.setattr(
        carrier_module,
        "lower_pauli_sum_into_raw_peps",
        corrupt_lowering,
    )
    carrier = QuimbPEPSCarrier(_circuit(SQUARE_EDGES))
    parent = carrier.state_vector()
    operator = _operator(
        (
            (0.7, "IIII", 1.0),
            (0.2j, "XIZI", 1.0),
        )
    )

    with pytest.raises(ValueError, match="frozen bond ledger"):
        carrier.apply_coherent_pauli_sum(operator)

    assert captured["dense_error"] == 0.0
    assert_allclose(carrier.state_vector(), parent, atol=0.0)
    assert carrier.residual_revision == 0


def test_bond_correct_amplitude_mutant_fails_dense_operator_action(
    monkeypatch,
):
    real_lower = carrier_module.lower_pauli_sum_into_raw_peps

    def corrupt_lowering(**kwargs):
        lowering = real_lower(**kwargs)
        tensor = kwargs["psi"][kwargs["site_order"][0]]
        damaged = tensor.data.copy()
        damaged.reshape(-1)[0] += 0.125 + 0.25j
        tensor.modify(data=damaged)
        return lowering

    monkeypatch.setattr(
        carrier_module,
        "lower_pauli_sum_into_raw_peps",
        corrupt_lowering,
    )
    carrier = QuimbPEPSCarrier(_circuit(SQUARE_EDGES))
    parent = carrier.state_vector()
    operator = _operator(
        (
            (0.7, "IIII", 1.0),
            (0.2j, "XIZI", 1.0),
        )
    )

    with pytest.raises(
        CarrierStateError,
        match="dense operator-action audit failed",
    ):
        carrier.apply_coherent_pauli_sum(operator)

    assert_allclose(carrier.state_vector(), parent, atol=0.0)
    assert carrier.residual_revision == 0


def test_lowerer_cannot_mutate_parent_growth_ledgers_before_raising(
    monkeypatch,
):
    def mutate_then_raise(**kwargs):
        edge = next(iter(kwargs["routed_rank_products"]))
        kwargs["routed_rank_products"][edge] = 97
        kwargs["refactor_operator_schmidt_products"][edge] = 89
        raise RuntimeError("fault after caller-prior mutation")

    monkeypatch.setattr(
        carrier_module,
        "lower_pauli_sum_into_raw_peps",
        mutate_then_raise,
    )
    carrier = QuimbPEPSCarrier(_circuit(SQUARE_EDGES))
    parent = carrier.state_vector()
    pepo_before = carrier.routed_rank_products
    refactor_before = carrier.refactor_operator_schmidt_products

    with pytest.raises(RuntimeError, match="caller-prior mutation"):
        carrier.apply_coherent_pauli_sum(
            _operator(((0.7, "IIII", 1.0), (0.2j, "XIZI", 1.0)))
        )

    assert carrier.routed_rank_products == pepo_before
    assert carrier.refactor_operator_schmidt_products == refactor_before
    assert_allclose(carrier.state_vector(), parent, atol=0.0)
    assert carrier.residual_revision == 0


def test_lowerer_prior_mutation_cannot_rebind_validator(monkeypatch):
    real_lower = carrier_module.lower_pauli_sum_into_raw_peps

    def mutate_then_return(**kwargs):
        edge = next(iter(kwargs["routed_rank_products"]))
        kwargs["routed_rank_products"][edge] = 97
        kwargs["refactor_operator_schmidt_products"][edge] = 89
        return real_lower(**kwargs)

    monkeypatch.setattr(
        carrier_module,
        "lower_pauli_sum_into_raw_peps",
        mutate_then_return,
    )
    carrier = QuimbPEPSCarrier(_circuit(SQUARE_EDGES))
    parent = carrier.state_vector()
    pepo_before = carrier.routed_rank_products
    refactor_before = carrier.refactor_operator_schmidt_products

    with pytest.raises(ValueError, match="caller prior"):
        carrier.apply_coherent_pauli_sum(
            _operator(((0.7, "IIII", 1.0), (0.2j, "XIZI", 1.0)))
        )

    assert carrier.routed_rank_products == pepo_before
    assert carrier.refactor_operator_schmidt_products == refactor_before
    assert_allclose(carrier.state_vector(), parent, atol=0.0)
    assert carrier.residual_revision == 0


def test_custom_site_order_controls_axes_route_and_edge_ledger():
    edges = (
        (10, 11),
        (11, 12),
        (20, 21),
        (21, 22),
        (10, 20),
        (11, 21),
        (12, 22),
    )
    site_order = (11, 10, 12, 21, 20, 22)
    circuit = _circuit(edges)
    circuit.apply_gates([("H", 10), ("CNOT", 10, 20)])
    carrier = QuimbPEPSCarrier(circuit, site_order=site_order)
    before = carrier.state_vector()
    terms = (
        (0.43, "IIIIII", 1.0),
        (-0.31j, "XIIIIZ", -1.0),
    )

    update = carrier.apply_coherent_pauli_sum(_operator(terms))

    assert_allclose(
        carrier.state_vector(),
        _independent_pauli_sum_action(terms, before),
        atol=2e-12,
    )
    assert update.sites == (11, 22)
    site_to_qubit = {site: qubit for qubit, site in enumerate(site_order)}
    for row in update.edge_bonds:
        assert row.qubit_edge == tuple(
            site_to_qubit[site] for site in row.site_edge
        )


def test_nontrivial_gauges_extend_and_future_native_gates_remain_correct():
    circuit = _circuit(SQUARE_EDGES)
    circuit.apply_gates(
        [
            ("H", 0),
            ("CNOT", 0, 1),
            ("H", 1),
            ("CNOT", 1, 3),
        ]
    )
    carrier = QuimbPEPSCarrier(circuit)
    before = carrier.state_vector()
    gauges_before = carrier.gauge_snapshot()
    terms = (
        (0.9, "IIII", 1.0),
        (-0.15j, "XIIZ", 1.0),
    )

    update = carrier.apply_coherent_pauli_sum(_operator(terms))
    expected = _independent_pauli_sum_action(terms, before)
    assert_allclose(carrier.state_vector(), expected, atol=2e-12)

    gauges_after = carrier.gauge_snapshot()
    for row in update.edge_bonds:
        index = row.bond_index
        if index not in gauges_before:
            continue
        if row.routed:
            expected_gauge = np.kron(
                gauges_before[index],
                np.ones(update.active_term_count),
            )
        else:
            expected_gauge = gauges_before[index]
        assert_allclose(gauges_after[index], expected_gauge, atol=0.0)

    future = carrier.circuit
    future.apply_gates([("H", 2), ("CNOT", 1, 3), ("CNOT", 2, 3)])
    hadamard = np.asarray(
        [[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128
    ) / np.sqrt(2.0)
    expected = _apply_one_site(expected, hadamard, 2, 4)
    expected = _apply_cnot(expected, 1, 3, 4)
    expected = _apply_cnot(expected, 2, 3, 4)
    continued = QuimbPEPSCarrier(future)
    assert_allclose(continued.state_vector(), expected, atol=5e-11)


def test_routed_gauge_fusion_names_old_bond_then_term_label_layout():
    circuit = _circuit(SQUARE_EDGES)
    circuit.apply_gates([("H", 0), ("CNOT", 0, 1)])
    routed_bond = circuit._psi.bond(0, 1)
    assert circuit._psi.ind_size(routed_bond) == 2
    gauge_before = np.asarray([2.0, 5.0], dtype=np.float64)
    circuit.gauges[routed_bond] = gauge_before.copy()
    carrier = QuimbPEPSCarrier(circuit)
    operator = _operator(
        (
            (0.7, "IIII", 1.0),
            (0.2j, "XIIZ", 1.0),
        )
    )

    update = carrier.apply_coherent_pauli_sum(operator)

    row = next(
        row for row in update.edge_bonds if row.bond_index == routed_bond
    )
    assert row.routed
    assert row.operator_bond == 2
    actual = carrier.gauge_snapshot()[routed_bond]
    old_bond_then_term_label = np.repeat(gauge_before, 2)
    term_label_then_old_bond = np.tile(gauge_before, 2)
    assert_allclose(actual, old_bond_then_term_label, atol=0.0)
    assert not np.array_equal(actual, term_label_then_old_bond)


def test_single_product_term_never_inflates_bonds():
    carrier = QuimbPEPSCarrier(_circuit(RECTANGLE_EDGES))
    before = carrier.state_vector()
    terms = ((0.2 - 0.4j, "XYZXYZ", 1.0j),)

    update = carrier.apply_coherent_pauli_sum(_operator(terms))

    assert_allclose(
        carrier.state_vector(),
        _independent_pauli_sum_action(terms, before),
        atol=1e-12,
    )
    assert update.active_term_count == 1
    assert update.dependence_set == ()
    assert update.routing_tree_edges == ()
    assert all(row.operator_bond == 1 for row in update.edge_bonds)


def test_state_pulls_back_a_generic_sum_once_and_records_both_forms():
    state = GCAPEPSState(
        StimCliffordFrame(2),
        QuimbPEPSCarrier(_circuit(((0, 1),))),
    )
    state.apply_clifford(stim.Circuit("H 0"))
    physical_before = (
        np.asarray(
            state.frame.as_stim_tableau().to_unitary_matrix(endian="big"),
            dtype=np.complex128,
        )
        @ state.carrier.state_vector()
    )
    terms = (
        (0.6, "II", 1.0),
        (0.2j, "ZI", 1.0),
    )

    event = state.apply_coherent_pauli_sum(_operator(terms))

    frame = np.asarray(
        state.frame.as_stim_tableau().to_unitary_matrix(endian="big"),
        dtype=np.complex128,
    )
    got = frame @ state.carrier.state_vector()
    expected = _independent_pauli_sum_action(terms, physical_before)
    assert_allclose(got, expected, atol=1e-12)
    assert event.operation == "pulled_coherent_pauli_sum"
    assert event.peps_gate_count_before == event.peps_gate_count_after
    assert event.residual_revision_after == (
        event.residual_revision_before + 1
    )
    assert event.physical_terms != event.pulled_back_terms


def test_direct_lowering_rejects_complex64_input_without_mutation():
    circuit = _circuit(SQUARE_EDGES)
    for tensor in circuit._psi:
        tensor.modify(data=tensor.data.astype(np.complex64))
    before = tuple(tensor.data.copy() for tensor in circuit._psi)

    with pytest.raises(TypeError, match="dtype must be complex128"):
        lower_pauli_sum_into_raw_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
            operator=_operator(((1.0, "IIII", 1.0),)),
            site_order=circuit.sites,
            graph_edges=circuit.edges,
        )

    for tensor, expected in zip(circuit._psi, before, strict=True):
        assert_allclose(tensor.data, expected, atol=0.0)


def test_convert_downgrade_fails_before_raw_peps_mutation():
    circuit = _circuit(SQUARE_EDGES)
    before = tuple(tensor.data.copy() for tensor in circuit._psi)

    with pytest.raises(TypeError, match="dtype must be complex128"):
        lower_pauli_sum_into_raw_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
            operator=_operator(((0.7, "IIII", 1.0), (0.2j, "XIZI", 1.0))),
            site_order=circuit.sites,
            graph_edges=circuit.edges,
            convert_array=lambda x: x.astype(np.complex64),
        )

    for tensor, expected in zip(circuit._psi, before, strict=True):
        assert_allclose(tensor.data, expected, atol=0.0)


def test_construction_ledger_and_total_guard_are_exact_and_atomic(
    monkeypatch,
):
    terms = ((0.7, "IIII", 1.0), (0.2j, "XIZI", 1.0))
    circuit = _circuit(SQUARE_EDGES)
    gauges_before = {
        index: gauge.copy() for index, gauge in circuit.gauges.items()
    }
    lowering = lower_pauli_sum_into_raw_peps(
        psi=circuit._psi,
        gauges=circuit.gauges,
        operator=_operator(terms),
        site_order=circuit.sites,
        graph_edges=circuit.edges,
        routed_rank_products={edge: 3 for edge in SQUARE_EDGES},
        refactor_operator_schmidt_products={edge: 2 for edge in SQUARE_EDGES},
    )
    ledger = lowering.resource_ledger
    assert ledger.operator_elements_total == sum(
        row.operator_elements for row in ledger.site_tensors
    )
    assert ledger.state_elements_after_total == sum(
        row.state_elements_after for row in ledger.site_tensors
    )
    for row in ledger.site_tensors:
        assert row.predicted_state_elements_after == row.state_elements_after
        assert row.operator_payload_bytes == (
            COMPLEX128_BYTES_PER_ELEMENT * row.operator_elements
        )
    for row in lowering.edge_bonds:
        assert row.predicted_state_bond_after == row.state_bond_after
        expected_pepo_factor = 2 if row.routed else 1
        expected_pepo_product = 6 if row.routed else 3
        assert row.pepo_rank_factor == expected_pepo_factor
        assert row.routed_rank_product_before == 3
        assert row.routed_rank_product_after == expected_pepo_product
        assert row.refactor_operator_schmidt_factor == 1
        assert row.refactor_operator_schmidt_product_before == 2
        assert row.refactor_operator_schmidt_product_after == 2
        assert row.total_bond_growth_product_before == 6
        assert row.total_bond_growth_product_after == (
            expected_pepo_product * 2
        )
    assert lowering.refactor_operator_schmidt_products_after == {
        row.site_edge: 2 for row in lowering.edge_bonds
    }
    assert lowering.total_bond_growth_products_after == {
        row.site_edge: row.routed_rank_product_after * 2
        for row in lowering.edge_bonds
    }

    blocked = _circuit(SQUARE_EDGES)
    before = tuple(tensor.data.copy() for tensor in blocked._psi)

    def allocation_must_not_run(**kwargs):
        raise AssertionError("operator allocation ran before total guard")

    monkeypatch.setattr(
        pepo_module,
        "_local_pepo_block",
        allocation_must_not_run,
    )
    limits = GCAPEPSResourceLimits(max_total_operator_elements=23)
    with pytest.raises(PEPOResourceError) as caught:
        lower_pauli_sum_into_raw_peps(
            psi=blocked._psi,
            gauges=blocked.gauges,
            operator=_operator(terms),
            site_order=blocked.sites,
            graph_edges=blocked.edges,
            resource_limits=limits,
        )
    assert caught.value.metric == "max_total_operator_elements"
    assert caught.value.predicted == 24
    for tensor, expected in zip(blocked._psi, before, strict=True):
        assert_allclose(tensor.data, expected, atol=0.0)

    first = lowering.resource_ledger.site_tensors[0].site
    lowering_site = circuit._psi[first]
    lowering_site.modify(data=lowering_site.data.astype(np.complex64))
    with pytest.raises(TypeError, match="dtype must be complex128"):
        validate_lowering_against_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
            lowering=lowering,
            expected_operator=_operator(terms),
            expected_site_order=circuit.sites,
            expected_resource_limits=lowering.resource_ledger.limits,
            expected_routed_rank_products={edge: 3 for edge in SQUARE_EDGES},
            expected_gauges_before=gauges_before,
            expected_refactor_operator_schmidt_products={
                edge: 2 for edge in SQUARE_EDGES
            },
        )


def test_total_growth_guard_composes_pepo_and_prior_refactor_before_allocation(
    monkeypatch,
):
    circuit = _circuit(SQUARE_EDGES)
    before = tuple(tensor.data.copy() for tensor in circuit._psi)

    def allocation_must_not_run(**kwargs):
        raise AssertionError(
            "operator allocation ran before total growth guard"
        )

    monkeypatch.setattr(
        pepo_module,
        "_local_pepo_block",
        allocation_must_not_run,
    )
    with pytest.raises(PEPOResourceError) as caught:
        lower_pauli_sum_into_raw_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
            operator=_operator(((0.7, "IIII", 1.0), (0.2j, "XIZI", 1.0))),
            site_order=circuit.sites,
            graph_edges=circuit.edges,
            resource_limits=GCAPEPSResourceLimits(
                max_total_bond_growth_product=3,
            ),
            refactor_operator_schmidt_products={
                edge: 2 for edge in SQUARE_EDGES
            },
        )

    assert caught.value.metric == "max_total_bond_growth_product"
    assert caught.value.predicted == 4
    for tensor, expected in zip(circuit._psi, before, strict=True):
        assert_allclose(tensor.data, expected, atol=0.0)


@pytest.mark.parametrize(
    ("metric", "limit", "predicted"),
    (
        ("max_local_operator_elements", 7, 8),
        ("max_total_operator_elements", 23, 24),
        ("max_local_candidate_tensor_elements", 3, 4),
        ("max_total_candidate_tensor_elements", 11, 12),
        ("max_predicted_bond_dimension", 1, 2),
        ("max_routed_rank_product", 1, 2),
        ("max_total_bond_growth_product", 1, 2),
    ),
)
def test_every_construction_resource_guard_refuses_before_allocation(
    monkeypatch,
    metric,
    limit,
    predicted,
):
    circuit = _circuit(SQUARE_EDGES)
    before = tuple(tensor.data.copy() for tensor in circuit._psi)
    gauges_before = {
        index: gauge.copy() for index, gauge in circuit.gauges.items()
    }

    def allocation_must_not_run(**kwargs):
        raise AssertionError("operator allocation ran before resource guard")

    monkeypatch.setattr(
        pepo_module,
        "_local_pepo_block",
        allocation_must_not_run,
    )
    limits = GCAPEPSResourceLimits(**{metric: limit})
    with pytest.raises(PEPOResourceError) as caught:
        lower_pauli_sum_into_raw_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
            operator=_operator(((0.7, "IIII", 1.0), (0.2j, "XIZI", 1.0))),
            site_order=circuit.sites,
            graph_edges=circuit.edges,
            resource_limits=limits,
        )

    assert caught.value.metric == metric
    assert caught.value.predicted == predicted
    for tensor, expected in zip(circuit._psi, before, strict=True):
        assert_allclose(tensor.data, expected, atol=0.0)
    assert set(circuit.gauges) == set(gauges_before)
    for index, expected in gauges_before.items():
        assert_allclose(circuit.gauges[index], expected, atol=0.0)


@pytest.mark.parametrize(
    "corruption",
    (
        "tree_extra_edge",
        "active_count",
        "routed",
        "bond_formula",
        "qubit_edge",
        "gauge_size",
        "gauge_value",
        "compressed",
        "rank_prior",
        "pepo_factor",
        "refactor_factor",
        "refactor_prior",
        "refactor_after",
        "total_before",
        "total_after",
        "factor_bool",
        "degree",
        "operator_formula",
        "site_formula",
    ),
)
def test_lowering_validator_recomputes_construction_formulas(corruption):
    circuit = _circuit(SQUARE_EDGES)
    operator = _operator(((0.7, "IIII", 1.0), (0.2j, "XIZI", 1.0)))
    if corruption == "gauge_value":
        for edge in SQUARE_EDGES:
            bond = circuit._psi.bond(*edge)
            circuit.gauges[bond] = np.linspace(
                1.0,
                2.0,
                circuit._psi.bond_size(*edge),
                dtype=np.float64,
            )
    gauges_before = {
        index: gauge.copy() for index, gauge in circuit.gauges.items()
    }
    lowering = lower_pauli_sum_into_raw_peps(
        psi=circuit._psi,
        gauges=circuit.gauges,
        operator=operator,
        site_order=circuit.sites,
        graph_edges=circuit.edges,
    )

    if corruption == "tree_extra_edge":
        bad_tree = replace(
            lowering.tree,
            vertices=tuple(sorted((*lowering.tree.vertices, 3))),
            edges=(*lowering.tree.edges, (0, 3)),
        )
        bad = replace(lowering, tree=bad_tree)
    elif corruption == "active_count":
        bad = replace(lowering, active_term_count=0)
    elif corruption == "gauge_value":
        row = next(
            candidate
            for candidate in lowering.edge_bonds
            if candidate.routed and candidate.gauge_present_before
        )
        circuit.gauges[row.bond_index].reshape(-1)[0] += 1.0
        bad = lowering
    elif corruption in (
        "routed",
        "bond_formula",
        "qubit_edge",
        "gauge_size",
        "compressed",
        "rank_prior",
        "pepo_factor",
        "refactor_factor",
        "refactor_prior",
        "refactor_after",
        "total_before",
        "total_after",
        "factor_bool",
    ):
        row_index = (
            next(
                index
                for index, candidate in enumerate(lowering.edge_bonds)
                if candidate.routed
            )
            if corruption
            in {
                "rank_prior",
                "pepo_factor",
                "refactor_factor",
                "refactor_prior",
                "refactor_after",
                "total_before",
                "total_after",
                "factor_bool",
            }
            else 0
        )
        row = lowering.edge_bonds[row_index]
        if corruption == "routed":
            bad_row = replace(row, routed=not row.routed)
        elif corruption == "bond_formula":
            bad_row = replace(
                row,
                state_bond_before=row.state_bond_before + 1,
            )
        elif corruption == "qubit_edge":
            bad_row = replace(row, qubit_edge=(98, 99))
        elif corruption == "gauge_size":
            bad_row = replace(
                row,
                gauge_size_after=(
                    999
                    if row.gauge_size_after is None
                    else row.gauge_size_after + 1
                ),
            )
        elif corruption == "compressed":
            bad_row = replace(row, compressed=True)
        elif corruption == "rank_prior":
            bad_row = replace(
                row,
                routed_rank_product_before=2,
                routed_rank_product_after=2 * row.pepo_rank_factor,
            )
        elif corruption == "pepo_factor":
            bad_row = replace(
                row,
                pepo_rank_factor=row.pepo_rank_factor + 1,
            )
        elif corruption == "refactor_factor":
            bad_row = replace(
                row,
                refactor_operator_schmidt_factor=2,
                refactor_operator_schmidt_product_after=2,
                total_bond_growth_product_after=(
                    2 * row.routed_rank_product_after
                ),
            )
        elif corruption == "refactor_prior":
            bad_row = replace(
                row,
                refactor_operator_schmidt_product_before=2,
            )
        elif corruption == "refactor_after":
            bad_row = replace(
                row,
                refactor_operator_schmidt_product_after=2,
            )
        elif corruption == "total_before":
            bad_row = replace(row, total_bond_growth_product_before=2)
        elif corruption == "total_after":
            bad_row = replace(
                row,
                total_bond_growth_product_after=(
                    row.total_bond_growth_product_after + 1
                ),
            )
        else:
            bad_row = replace(row, refactor_operator_schmidt_factor=True)
        bad_edges = list(lowering.edge_bonds)
        bad_edges[row_index] = bad_row
        bad = replace(
            lowering,
            edge_bonds=tuple(bad_edges),
        )
    else:
        site_row = lowering.resource_ledger.site_tensors[0]
        if corruption == "degree":
            bad_site = replace(
                site_row,
                routed_tree_degree=site_row.routed_tree_degree + 1,
            )
        elif corruption == "operator_formula":
            bad_site = replace(
                site_row,
                operator_elements=site_row.operator_elements + 1,
                operator_payload_bytes=site_row.operator_payload_bytes + 16,
            )
        else:
            bad_value = site_row.state_elements_before + 1
            bad_site = replace(
                site_row,
                state_elements_before=bad_value,
                state_payload_bytes_before=16 * bad_value,
            )
        bad_rows = (bad_site, *lowering.resource_ledger.site_tensors[1:])
        bad_ledger = replace(
            lowering.resource_ledger,
            site_tensors=bad_rows,
        )
        bad = replace(lowering, resource_ledger=bad_ledger)

    with pytest.raises(ValueError):
        validate_lowering_against_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
            lowering=bad,
            expected_operator=operator,
            expected_site_order=circuit.sites,
            expected_resource_limits=lowering.resource_ledger.limits,
            expected_routed_rank_products=None,
            expected_gauges_before=gauges_before,
            expected_refactor_operator_schmidt_products=None,
        )


def test_lowering_validator_reenforces_declared_caller_limits():
    circuit = _circuit(SQUARE_EDGES)
    operator = _operator(((0.7, "IIII", 1.0), (0.2j, "XIZI", 1.0)))
    gauges_before = {
        index: gauge.copy() for index, gauge in circuit.gauges.items()
    }
    lowering = lower_pauli_sum_into_raw_peps(
        psi=circuit._psi,
        gauges=circuit.gauges,
        operator=operator,
        site_order=circuit.sites,
        graph_edges=circuit.edges,
    )
    impossible_limits = replace(
        lowering.resource_ledger.limits,
        max_local_operator_elements=1,
    )
    bad_ledger = replace(
        lowering.resource_ledger,
        limits=impossible_limits,
    )
    bad = replace(
        lowering,
        max_local_operator_elements=1,
        resource_ledger=bad_ledger,
    )

    with pytest.raises(PEPOResourceError) as caught:
        validate_lowering_against_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
            lowering=bad,
            expected_operator=operator,
            expected_site_order=circuit.sites,
            expected_resource_limits=impossible_limits,
            expected_routed_rank_products=None,
            expected_gauges_before=gauges_before,
            expected_refactor_operator_schmidt_products=None,
        )

    assert caught.value.metric == "max_local_operator_elements"
    assert caught.value.stage == "tree_pepo_construction_validation"
