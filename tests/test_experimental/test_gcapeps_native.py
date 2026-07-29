import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose

import quimb.tensor as qtn
from quimb.tensor.circuit.gates import Gate
from quimb.experimental.gcapeps import (
    CoherentPauliSum,
    CoherentPauliTerm,
    QubitPauliWord,
    QuimbPEPSCarrier,
    RoutingError,
    compile_native_pauli_rotation,
    execute_native_pauli_rotation,
)


_C128 = np.dtype(np.complex128)
_PATH4_EDGES = ((0, 1), (1, 2), (2, 3))


def _as_raw_gate(matrix, sites):
    matrix = np.ascontiguousarray(matrix, dtype=np.complex128)
    assert matrix.dtype == _C128
    assert matrix.flags.c_contiguous
    return Gate.from_raw(matrix, qubits=tuple(sites))


def _circuit(edges, *, max_bond=None, cutoff=0.0, dtype="complex128"):
    return qtn.CircuitPEPSSimpleUpdate(
        edges=edges,
        max_bond=max_bond,
        cutoff=cutoff,
        renorm=False,
        gauge_smudge=0.0,
        equilibrate_every=None,
        gate_opts={
            "cutoff_mode": "rel",
            "method": "svd",
        },
        dtype=dtype,
    )


def _dense_state(circuit, site_order):
    psi = circuit.psi
    physical_inds = tuple(psi.site_ind(site) for site in site_order)
    return np.asarray(
        psi.to_dense(
            physical_inds,
            to_qarray=False,
            to_ket=False,
            optimize="greedy",
        )
    ).reshape(-1)


def _cnot_matrix(num_qubits, control, target):
    dimension = 1 << num_qubits
    matrix = np.zeros((dimension, dimension), dtype=np.complex128)
    control_mask = 1 << (num_qubits - 1 - control)
    target_mask = 1 << (num_qubits - 1 - target)
    for source in range(dimension):
        destination = source
        if source & control_mask:
            destination ^= target_mask
        matrix[destination, source] = 1.0
    return matrix


def _literal_zz_rotation(angle):
    u = np.exp(-0.5j * angle)
    return np.ascontiguousarray(
        np.diag((u, np.conjugate(u), np.conjugate(u), u)),
        dtype=np.complex128,
    )


def _independent_pauli_action(state, labels, phase):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    num_qubits = len(labels)
    out = np.zeros_like(state)
    for source, amplitude in enumerate(state):
        target = source
        factor = complex(phase)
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


def _independent_pauli_rotation(state, labels, phase, angle):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    return np.cos(0.5 * angle) * state - 1.0j * np.sin(
        0.5 * angle
    ) * _independent_pauli_action(state, labels, phase)


def _basis_circuit(
    basis_index,
    *,
    num_qubits=2,
    edges=((0, 1),),
):
    circuit = _circuit(edges)
    for qubit in range(num_qubits):
        mask = 1 << (num_qubits - 1 - qubit)
        if basis_index & mask:
            circuit.apply_gates(
                (
                    _as_raw_gate(
                        [[0.0, 1.0], [1.0, 0.0]],
                        (qubit,),
                    ),
                )
            )
    return circuit


def _compiled_operator(
    plan,
    *,
    num_qubits=2,
    edges=((0, 1),),
):
    site_order = tuple(range(num_qubits))
    dimension = 1 << num_qubits
    columns = []
    for basis_index in range(dimension):
        circuit = _basis_circuit(
            basis_index,
            num_qubits=num_qubits,
            edges=edges,
        )
        before = _dense_state(circuit, site_order).copy()
        gate_count_before = circuit.num_gates

        result = execute_native_pauli_rotation(circuit, plan)
        assert result.plan == plan
        assert result.plan_digest_sha256 == plan.plan_digest_sha256
        assert result.ledger.plan_digest_sha256 == plan.plan_digest_sha256

        # Execution is functional: even successful execution cannot mutate the
        # caller-owned candidate.
        assert circuit.num_gates == gate_count_before
        assert_allclose(_dense_state(circuit, site_order), before, atol=0.0)

        appended = result.circuit.gates[gate_count_before:]
        assert len(appended) == len(plan.steps)
        for gate in appended:
            assert gate.params == "raw"
            raw = np.asarray(gate.array)
            assert raw.dtype == _C128
            assert raw.flags.c_contiguous
        columns.append(_dense_state(result.circuit, site_order))
    return np.column_stack(columns)


@pytest.mark.gcapeps_clause("lemma3_operator_equality")
def test_two_site_native_matches_literal_uzz_on_every_basis_column():
    angle = np.float64(0.37)
    word = QubitPauliWord.from_labels("ZZ")
    plan = compile_native_pauli_rotation(
        word,
        angle,
        site_order=(0, 1),
        graph_edges=((0, 1),),
    )

    implemented = _compiled_operator(plan)
    expected = _literal_zz_rotation(angle)

    assert plan.support == (0, 1)
    assert plan.support_sites == (0, 1)
    assert plan.precision_dtype == "complex128"
    assert tuple(step.step_index for step in plan.steps) == tuple(
        range(len(plan.steps))
    )
    assert all(len(step.matrix_sha256) == 64 for step in plan.steps)
    assert_allclose(implemented, expected, rtol=0.0, atol=1e-12)

    # A one-input check is not an operator check. Moving RZ off the routing
    # root produces a different 4x4 operator, and the full-basis fixture
    # detects it.
    root = plan.routing_root
    other = 1 if root == 0 else 0
    cnot = _cnot_matrix(2, control=other, target=root)
    rz = np.diag(
        (
            np.exp(-0.5j * angle),
            np.exp(0.5j * angle),
        )
    ).astype(np.complex128)
    identity = np.eye(2, dtype=np.complex128)
    correct_local = (
        np.kron(rz, identity) if root == 0 else np.kron(identity, rz)
    )
    wrong_local = np.kron(identity, rz) if root == 0 else np.kron(rz, identity)
    assert_allclose(cnot @ correct_local @ cnot, expected, atol=1e-12)
    with pytest.raises(AssertionError):
        assert_allclose(cnot @ wrong_local @ cnot, expected, atol=1e-12)


def _normalized_product_gate(alpha, beta):
    vector = np.asarray((alpha, beta), dtype=np.complex128)
    vector /= np.linalg.norm(vector)
    matrix = np.asarray(
        (
            (vector[0], -np.conjugate(vector[1])),
            (vector[1], np.conjugate(vector[0])),
        ),
        dtype=np.complex128,
    )
    assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-14)
    return matrix, vector


def test_remote_signed_rotation_uses_graph_edges_and_restores_router_sites():
    local_specs = (
        (0.31 + 0.17j, -0.27 + 0.89j),
        (-0.44 + 0.12j, 0.73 + 0.19j),
        (0.22 - 0.68j, -0.57 + 0.41j),
        (0.61 + 0.09j, 0.18 - 0.75j),
    )
    circuit = _circuit(_PATH4_EDGES)
    local_vectors = []
    for site, (alpha, beta) in enumerate(local_specs):
        gate, vector = _normalized_product_gate(alpha, beta)
        circuit.apply_gates((_as_raw_gate(gate, (site,)),))
        local_vectors.append(vector)
    input_state = local_vectors[0]
    for vector in local_vectors[1:]:
        input_state = np.kron(input_state, vector)
    assert_allclose(
        _dense_state(circuit, (0, 1, 2, 3)),
        input_state,
        atol=1e-13,
    )

    angle = np.float64(0.43)
    word = QubitPauliWord.from_labels("XIIY", phase=-1.0)
    plan = compile_native_pauli_rotation(
        word,
        angle,
        site_order=(0, 1, 2, 3),
        graph_edges=_PATH4_EDGES,
    )
    repeated = compile_native_pauli_rotation(
        word,
        angle,
        site_order=(0, 1, 2, 3),
        graph_edges=_PATH4_EDGES,
    )
    before = _dense_state(circuit, (0, 1, 2, 3)).copy()
    gate_count_before = circuit.num_gates

    result = execute_native_pauli_rotation(circuit, plan)
    got = _dense_state(result.circuit, (0, 1, 2, 3))
    expected = _independent_pauli_rotation(
        input_state,
        "XIIY",
        -1.0,
        angle,
    )
    implemented_operator = _compiled_operator(
        plan,
        num_qubits=4,
        edges=_PATH4_EDGES,
    )
    reference_columns = []
    for basis_index in range(16):
        basis = np.zeros(16, dtype=np.complex128)
        basis[basis_index] = 1.0
        reference_columns.append(
            _independent_pauli_rotation(
                basis,
                "XIIY",
                -1.0,
                angle,
            )
        )
    reference_operator = np.column_stack(reference_columns)

    assert plan == repeated
    assert plan.signed_angle_radians == pytest.approx(-angle, abs=0.0)
    assert plan.support == (0, 3)
    assert plan.routing_root == 3
    assert plan.routing_vertices == (0, 1, 2, 3)
    assert plan.routing_tree_edges == _PATH4_EDGES
    assert all(
        set(step.qubits).issubset({0, 3})
        for step in plan.steps
        if step.role in {"basis_pre", "basis_post"}
    )
    graph_edge_sets = {frozenset(edge) for edge in _PATH4_EDGES}
    assert all(
        frozenset(step.sites) in graph_edge_sets
        for step in plan.steps
        if step.is_two_site
    )
    assert tuple(
        (step.gate_kind, step.qubits)
        for step in plan.steps
        if step.is_two_site
    ) == (
        ("SWAP", (0, 1)),
        ("SWAP", (1, 2)),
        ("CX", (2, 3)),
        ("SWAP", (1, 2)),
        ("SWAP", (0, 1)),
        ("SWAP", (0, 1)),
        ("SWAP", (1, 2)),
        ("CX", (2, 3)),
        ("SWAP", (1, 2)),
        ("SWAP", (0, 1)),
    )

    # Exact agreement on an asymmetric complex state checks the two router
    # qubits as live data, not clean |0> workspaces.
    assert_allclose(got, expected, rtol=0.0, atol=2e-12)
    # The complete reconstruction makes every router computational-basis
    # assignment live and checks the compiled operator, not one state action.
    assert_allclose(
        implemented_operator,
        reference_operator,
        rtol=0.0,
        atol=2e-12,
    )
    assert circuit.num_gates == gate_count_before
    assert_allclose(_dense_state(circuit, (0, 1, 2, 3)), before, atol=0.0)
    assert result.ledger.positive_discarded_event_count == 0


def test_carrier_default_tree_and_native_copy_preserves_opt_in():
    angle = np.float64(0.29)
    word = QubitPauliWord.from_labels("ZZ")
    tree = QuimbPEPSCarrier(_circuit(((0, 1),)))
    native = QuimbPEPSCarrier(
        _circuit(((0, 1),)),
        pauli_rotation_strategy="native_simple_update",
    )
    native_copy = native.copy()
    native_before = native.state_vector()

    native_update = native_copy.apply_pauli_rotation(word, angle)
    tree_update = tree.apply_pauli_rotation(word, angle)

    assert tree.pauli_rotation_strategy == "exact_tree"
    assert native.pauli_rotation_strategy == "native_simple_update"
    assert native_copy.pauli_rotation_strategy == "native_simple_update"
    assert tree_update.strategy == "exact_tree_routed_coherent_pepo"
    assert native_update.strategy == (
        "native_graph_local_pauli_rotation_simple_update"
    )
    assert tree_update.native_plan is None
    assert tree_update.native_truncation_ledger is None
    assert native_update.native_plan is not None
    assert native_update.native_truncation_ledger is not None
    assert tree.num_gates == 0
    assert native_copy.num_gates == len(native_update.native_plan.steps)
    assert_allclose(native.state_vector(), native_before, atol=0.0)
    assert native.num_gates == 0
    assert_allclose(
        native_copy.state_vector(),
        tree.state_vector(),
        atol=1e-12,
    )


def test_generic_coherent_sum_stays_exact_tree_with_native_opt_in():
    carrier = QuimbPEPSCarrier(
        _circuit(((0, 1),)),
        pauli_rotation_strategy="native_simple_update",
    )
    before = carrier.state_vector()
    operator = CoherentPauliSum(
        (
            CoherentPauliTerm(
                np.complex128(0.7 + 0.1j),
                QubitPauliWord.from_labels("II"),
            ),
            CoherentPauliTerm(
                np.complex128(-0.2j),
                QubitPauliWord.from_labels("XZ"),
            ),
        )
    )

    update = carrier.apply_coherent_pauli_sum(operator)
    expected = (0.7 + 0.1j) * before - 0.2j * _independent_pauli_action(
        before, "XZ", 1.0
    )

    assert update.strategy == "exact_tree_routed_coherent_pepo"
    assert update.native_plan is None
    assert update.native_truncation_ledger is None
    assert carrier.num_gates == 0
    assert_allclose(carrier.state_vector(), expected, atol=1e-12)


def test_native_compiler_rejects_nonhermitian_empty_and_disconnected_words():
    common = {
        "angle_radians": np.float64(0.2),
        "site_order": (0, 1),
        "graph_edges": ((0, 1),),
    }
    with pytest.raises(ValueError, match="Hermitian"):
        compile_native_pauli_rotation(
            QubitPauliWord.from_labels("XZ", phase=1.0j),
            **common,
        )
    with pytest.raises(ValueError, match="weight at least 2"):
        compile_native_pauli_rotation(
            QubitPauliWord.from_labels("II"),
            **common,
        )
    with pytest.raises(
        (ValueError, RoutingError),
        match="connect|route|graph",
    ):
        compile_native_pauli_rotation(
            QubitPauliWord.from_labels("XIX"),
            np.float64(0.2),
            site_order=(0, 1, 2),
            graph_edges=((0, 1),),
        )


def test_hash_and_plan_corruption_fail_without_mutating_input_circuit():
    plan = compile_native_pauli_rotation(
        QubitPauliWord.from_labels("ZZ"),
        np.float64(0.31),
        site_order=(0, 1),
        graph_edges=((0, 1),),
    )
    circuit = _circuit(((0, 1),))
    before = _dense_state(circuit, (0, 1)).copy()
    gates_before = circuit.gates
    gauges_before = {
        index: np.asarray(value).copy()
        for index, value in circuit.gauges.items()
    }

    bad_hash = copy.deepcopy(plan)
    object.__setattr__(
        bad_hash.steps[0],
        "matrix_sha256",
        "0" * 64,
    )
    bad_order = copy.deepcopy(plan)
    object.__setattr__(
        bad_order,
        "steps",
        tuple(reversed(bad_order.steps)),
    )
    for damaged in (bad_hash, bad_order):
        with pytest.raises(ValueError):
            execute_native_pauli_rotation(circuit, damaged)
        assert circuit.gates == gates_before
        assert_allclose(_dense_state(circuit, (0, 1)), before, atol=0.0)
        assert set(circuit.gauges) == set(gauges_before)
        for index, value in gauges_before.items():
            assert_allclose(circuit.gauges[index], value, atol=0.0)


def _assert_plan_rejected_atomically(circuit, damaged_plan):
    site_order = tuple(circuit.sites)
    before = _dense_state(circuit, site_order).copy()
    gates_before = circuit.gates
    gauges_before = {
        index: np.asarray(value).copy()
        for index, value in circuit.gauges.items()
    }

    with pytest.raises(ValueError):
        execute_native_pauli_rotation(circuit, damaged_plan)

    assert circuit.gates == gates_before
    assert_allclose(_dense_state(circuit, site_order), before, atol=0.0)
    assert set(circuit.gauges) == set(gauges_before)
    for index, value in gauges_before.items():
        assert_allclose(circuit.gauges[index], value, atol=0.0)


def _two_site_canonical_plan():
    return compile_native_pauli_rotation(
        QubitPauliWord.from_labels("ZZ"),
        np.float64(0.31),
        site_order=(0, 1),
        graph_edges=((0, 1),),
    )


def test_canonical_plan_rejects_valid_hash_reindexed_gate_omission():
    plan = _two_site_canonical_plan()
    damaged = copy.deepcopy(plan)
    remaining = list(copy.deepcopy(damaged.steps[1:]))
    for step_index, step in enumerate(remaining):
        object.__setattr__(step, "step_index", step_index)
    object.__setattr__(damaged, "steps", tuple(remaining))

    assert tuple(step.step_index for step in damaged.steps) == tuple(
        range(len(damaged.steps))
    )
    assert tuple(step.matrix_sha256 for step in damaged.steps) == tuple(
        step.matrix_sha256 for step in plan.steps[1:]
    )
    _assert_plan_rejected_atomically(_circuit(((0, 1),)), damaged)


def test_canonical_plan_rejects_valid_hash_rz_moved_to_wrong_site():
    plan = _two_site_canonical_plan()
    damaged = copy.deepcopy(plan)
    rz_step = next(step for step in damaged.steps if step.gate_kind == "RZ")
    original_hash = rz_step.matrix_sha256
    wrong_qubit = 0 if rz_step.qubits != (0,) else 1
    object.__setattr__(rz_step, "qubits", (wrong_qubit,))
    object.__setattr__(rz_step, "sites", (wrong_qubit,))

    assert rz_step.matrix_sha256 == original_hash
    _assert_plan_rejected_atomically(_circuit(((0, 1),)), damaged)


def test_canonical_plan_rejects_angle_and_word_metadata_mismatch():
    plan = _two_site_canonical_plan()

    wrong_angle = copy.deepcopy(plan)
    changed_angle = wrong_angle.angle_radians + 0.125
    object.__setattr__(wrong_angle, "angle_radians", changed_angle)
    object.__setattr__(
        wrong_angle,
        "signed_angle_radians",
        changed_angle * wrong_angle.pauli_phase.real,
    )

    wrong_word = copy.deepcopy(plan)
    object.__setattr__(
        wrong_word,
        "pauli_word",
        QubitPauliWord.from_labels("XX"),
    )

    for damaged in (wrong_angle, wrong_word):
        _assert_plan_rejected_atomically(_circuit(((0, 1),)), damaged)


def test_canonical_plan_rejects_graph_and_site_order_mismatch():
    path_plan = compile_native_pauli_rotation(
        QubitPauliWord.from_labels("ZIIZ"),
        np.float64(0.27),
        site_order=(0, 1, 2, 3),
        graph_edges=_PATH4_EDGES,
    )
    cycle_edges = _PATH4_EDGES + ((0, 3),)
    _assert_plan_rejected_atomically(_circuit(cycle_edges), path_plan)

    site_order_damaged = copy.deepcopy(_two_site_canonical_plan())
    object.__setattr__(site_order_damaged, "site_order", (1, 0))
    object.__setattr__(site_order_damaged, "graph_edges", ((1, 0),))
    _assert_plan_rejected_atomically(
        _circuit(((0, 1),)),
        site_order_damaged,
    )


def test_native_executor_rejects_complex64_state_without_mutation():
    plan = compile_native_pauli_rotation(
        QubitPauliWord.from_labels("ZZ"),
        np.float64(0.31),
        site_order=(0, 1),
        graph_edges=((0, 1),),
    )
    circuit = _circuit(((0, 1),), dtype="complex64")
    before = _dense_state(circuit, (0, 1)).copy()

    with pytest.raises(TypeError, match="complex128"):
        execute_native_pauli_rotation(circuit, plan)

    assert circuit.num_gates == 0
    assert_allclose(_dense_state(circuit, (0, 1)), before, atol=0.0)
