from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
import stim
from numpy.testing import assert_allclose

import quimb.experimental.gcapeps.compression as compression_module
import quimb.tensor as qtn
from quimb.experimental.gcapeps import (
    EdgeBondUpdate,
    GCAPEPSResourceLimits,
    GCAPEPSState,
    PEPOResourceError,
    QubitPauliWord,
    QuimbPEPSCarrier,
    StimCliffordFrame,
    execute_tree_identity_compression,
)
from quimb.tensor.circuit.gates import Gate
from quimb.tensor.circuit.peps import CircuitPEPSSimpleUpdate

_C128 = np.dtype(np.complex128)
_F64 = np.dtype(np.float64)
_PATH3 = ((0, 1), (1, 2))
_PATH4 = ((0, 1), (1, 2), (2, 3))


def _raw_gate(matrix, sites):
    return Gate.from_raw(
        np.ascontiguousarray(matrix, dtype=np.complex128),
        qubits=tuple(sites),
    )


def _strict_circuit(edges, *, max_bond=None):
    return qtn.CircuitPEPSSimpleUpdate(
        edges=edges,
        max_bond=max_bond,
        cutoff=0.0,
        renorm=False,
        gauge_smudge=1e-12,
        equilibrate_every=None,
        gate_opts={
            "cutoff_mode": "rel",
            "method": "svd",
            "absorb": None,
            "power": 1.0,
        },
        dtype="complex128",
    )


def _dense(circuit, sites):
    psi = circuit.psi
    physical = tuple(psi.site_ind(site) for site in sites)
    vector = np.asarray(
        psi.to_dense(
            physical,
            to_qarray=False,
            to_ket=False,
            optimize="greedy",
        )
    ).reshape(-1)
    assert vector.dtype == _C128
    return vector


def _basis_circuit(index, *, num_qubits=2, edges=((0, 1),)):
    circuit = _strict_circuit(edges, max_bond=None)
    for qubit in range(num_qubits):
        mask = 1 << (num_qubits - 1 - qubit)
        if index & mask:
            circuit.apply_gates(
                (
                    _raw_gate(
                        ((0.0, 1.0), (1.0, 0.0)),
                        (qubit,),
                    ),
                )
            )
    return circuit


def _independent_pauli_rotation(state, labels, angle):
    state = np.asarray(state, dtype=np.complex128)
    pauli = np.array(state, copy=True)
    for source, amplitude in enumerate(state):
        target = source
        factor = 1.0 + 0.0j
        for qubit, label in enumerate(labels):
            mask = 1 << (len(labels) - 1 - qubit)
            bit = bool(source & mask)
            if label == "X":
                target ^= mask
            elif label == "Y":
                target ^= mask
                factor *= -1.0j if bit else 1.0j
            elif label == "Z" and bit:
                factor *= -1.0
        pauli[target] = factor * amplitude
    return np.cos(0.5 * angle) * state - 1.0j * np.sin(0.5 * angle) * pauli


def _carrier_snapshot(carrier):
    return {
        "vector": carrier.state_vector(),
        "gauges": carrier.gauge_snapshot(),
        "gates": carrier.num_gates,
        "revision": carrier.residual_revision,
        "epoch": carrier.construction_epoch,
        "pepo": carrier.routed_rank_products,
        "refactor": carrier.refactor_operator_schmidt_products,
    }


def _assert_carrier_snapshot(carrier, snapshot):
    assert_allclose(carrier.state_vector(), snapshot["vector"], atol=0.0)
    assert carrier.num_gates == snapshot["gates"]
    assert carrier.residual_revision == snapshot["revision"]
    assert carrier.construction_epoch == snapshot["epoch"]
    assert carrier.routed_rank_products == snapshot["pepo"]
    assert carrier.refactor_operator_schmidt_products == snapshot["refactor"]
    got_gauges = carrier.gauge_snapshot()
    assert set(got_gauges) == set(snapshot["gauges"])
    for index in got_gauges:
        assert np.array_equal(got_gauges[index], snapshot["gauges"][index])


def _exact_construction(word, *, edges, max_bond=None):
    carrier = QuimbPEPSCarrier(
        _strict_circuit(edges, max_bond=max_bond),
        pauli_rotation_strategy="exact_tree",
        contraction_optimize="greedy",
    )
    update = carrier.apply_pauli_rotation(word, np.float64(0.37))
    return carrier.circuit, update


def test_opt_in_separates_construction_and_compression_ledgers():
    circuit = _strict_circuit(_PATH3, max_bond=4)
    default = QuimbPEPSCarrier(circuit)
    compressed = QuimbPEPSCarrier(
        circuit,
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    copied = compressed.copy()
    update = copied.apply_pauli_rotation(
        QubitPauliWord.from_labels("XIX"),
        np.float64(0.31),
    )

    assert default.pauli_rotation_strategy == "exact_tree"
    assert default.construction_epoch == 0
    assert compressed.pauli_rotation_strategy == (
        "exact_tree_then_native_compress"
    )
    assert copied.compression_evidence is True
    assert copied.construction_epoch == 1
    assert copied.num_gates == 0
    assert update.strategy == "exact_tree_then_native_identity_compress"
    assert update.resource_ledger is not None
    assert update.tree_compression_ledger is not None
    assert update.native_plan is None
    assert update.native_truncation_ledger is None
    assert all(not row.compressed for row in update.edge_bonds)
    assert not hasattr(update.edge_bonds[0], "kept_bond_dimension")
    split = update.tree_compression_ledger.split_records[0]
    assert not hasattr(split, "pepo_rank_factor")
    assert not hasattr(split, "refactor_operator_schmidt_factor")
    assert all(value == 1 for _, value in copied.routed_rank_products)
    assert all(
        value == 1 for _, value in copied.refactor_operator_schmidt_products
    )
    with pytest.raises(ValueError, match="requires"):
        QuimbPEPSCarrier(circuit, compression_evidence=True)


def test_untruncated_matches_exact_tree_and_dense_on_all_columns():
    word = QubitPauliWord.from_labels("XX")
    angle = np.float64(0.43)
    columns = []
    expected_columns = []
    for basis_index in range(4):
        source = _basis_circuit(basis_index)
        before = _dense(source, (0, 1))
        gate_count = source.num_gates
        exact = QuimbPEPSCarrier(
            source,
            pauli_rotation_strategy="exact_tree",
            contraction_optimize="greedy",
        )
        compressed = QuimbPEPSCarrier(
            source,
            pauli_rotation_strategy="exact_tree_then_native_compress",
            compression_evidence=True,
            contraction_optimize="greedy",
        )

        exact.apply_pauli_rotation(word, angle)
        update = compressed.apply_pauli_rotation(word, angle)
        got = compressed.state_vector()
        expected = _independent_pauli_rotation(before, "XX", angle)

        assert compressed.num_gates == gate_count
        assert update.tree_compression_ledger.configured_max_bond is None
        assert all(
            row.cause == "none"
            for row in update.tree_compression_ledger.split_records
        )
        assert_allclose(got, exact.state_vector(), rtol=0.0, atol=2e-12)
        assert_allclose(got, expected, rtol=0.0, atol=2e-12)
        columns.append(got)
        expected_columns.append(expected)
    assert_allclose(
        np.column_stack(columns),
        np.column_stack(expected_columns),
        rtol=0.0,
        atol=2e-12,
    )


def test_forced_cap_has_positive_tail_and_complete_vector_error():
    word = QubitPauliWord.from_labels("XX")
    angle = np.float64(0.71)
    exact = QuimbPEPSCarrier(
        _strict_circuit(((0, 1),), max_bond=None),
        contraction_optimize="greedy",
    )
    compressed = QuimbPEPSCarrier(
        _strict_circuit(((0, 1),), max_bond=1),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )

    exact.apply_pauli_rotation(word, angle)
    update = compressed.apply_pauli_rotation(word, angle)
    row = update.tree_compression_ledger.split_records[0]
    complete_vector_error = float(
        np.linalg.norm(compressed.state_vector() - exact.state_vector())
    )

    assert row.full_bond_dimension == 2
    assert row.kept_bond_dimension == 1
    assert row.cause == "max_bond"
    assert row.discarded_squared_weight > 1e-12
    assert row.positive_discarded_weight is True
    assert update.tree_compression_ledger.positive_discarded_event_count == 1
    assert update.truncation_applied is True
    assert complete_vector_error > 1e-6
    assert compressed.max_bond_dimension == 1


def test_second_update_starts_new_epoch_with_products_one():
    carrier = QuimbPEPSCarrier(
        _strict_circuit(_PATH3, max_bond=8),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    word = QubitPauliWord.from_labels("XIX")
    first = carrier.apply_pauli_rotation(word, np.float64(0.21))
    second = carrier.apply_pauli_rotation(word, np.float64(-0.17))

    assert first.construction_epoch_before == 0
    assert first.construction_epoch_after == 1
    assert second.construction_epoch_before == 1
    assert second.construction_epoch_after == 2
    assert carrier.construction_epoch == 2
    for update in (first, second):
        for row in update.edge_bonds:
            assert row.routed_rank_product_before == 1
            assert row.refactor_operator_schmidt_product_before == 1
            assert row.refactor_operator_schmidt_factor == 1
            assert row.routed_rank_product_after == (
                row.routed_rank_product_before * row.pepo_rank_factor
            )
    assert all(value == 1 for _, value in carrier.routed_rank_products)
    assert all(
        value == 1 for _, value in carrier.refactor_operator_schmidt_products
    )


def test_shadow_and_no_shadow_replays_have_identical_final_carriers():
    circuit = _strict_circuit(_PATH3, max_bond=2)
    kwargs = {
        "pauli_rotation_strategy": "exact_tree_then_native_compress",
        "contraction_optimize": "greedy",
    }
    no_shadow = QuimbPEPSCarrier(
        circuit,
        compression_evidence=False,
        **kwargs,
    )
    instrumented = QuimbPEPSCarrier(
        circuit,
        compression_evidence=True,
        **kwargs,
    )
    word = QubitPauliWord.from_labels("XIX")

    no_shadow_update = no_shadow.apply_pauli_rotation(
        word,
        np.float64(0.61),
    )
    instrumented_update = instrumented.apply_pauli_rotation(
        word,
        np.float64(0.61),
    )

    assert_allclose(
        no_shadow.state_vector(),
        instrumented.state_vector(),
        rtol=0.0,
        atol=2e-12,
    )
    assert no_shadow.num_gates == instrumented.num_gates == 0
    for no_row, evidence_row in zip(
        no_shadow_update.tree_compression_ledger.split_records,
        instrumented_update.tree_compression_ledger.split_records,
    ):
        assert no_row.full_singular_values is None
        assert no_row.discarded_squared_weight is None
        assert no_row.cause == "not_observed_without_shadow"
        assert evidence_row.full_singular_values is not None
        assert evidence_row.shadow_pre_split_state_sha256 == (
            evidence_row.pre_split_state_sha256
        )


def test_executor_uses_only_raw_gate_simple_with_fresh_pinned_options(
    monkeypatch,
):
    word = QubitPauliWord.from_labels("XIX")
    circuit, construction = _exact_construction(
        word,
        edges=_PATH3,
        max_bond=4,
    )
    observed = []
    tn_type = type(circuit._psi)
    original_gate_simple = tn_type.gate_simple_

    def watched_gate_simple(self, gate, where, gauges, **options):
        assert np.asarray(gate).dtype == _C128
        assert np.asarray(gate).flags.c_contiguous
        assert options["info"] == {}
        observed.append((tuple(where), id(options["info"]), dict(options)))
        return original_gate_simple(self, gate, where, gauges, **options)

    def forbidden_public_gate(*args, **kwargs):
        raise AssertionError("public physical-gate path was used")

    def forbidden_psi_property(self):
        raise AssertionError("compression touched candidate.psi")

    monkeypatch.setattr(tn_type, "gate_simple_", watched_gate_simple)
    monkeypatch.setattr(
        CircuitPEPSSimpleUpdate,
        "apply_gates",
        forbidden_public_gate,
    )
    monkeypatch.setattr(
        CircuitPEPSSimpleUpdate,
        "psi",
        property(forbidden_psi_property),
    )
    gate_count = circuit.num_gates

    result = execute_tree_identity_compression(
        circuit,
        construction_edge_bonds=construction.edge_bonds,
        routing_tree_edges=construction.routing_tree_edges,
        construction_epoch=0,
        shadow_evidence=False,
    )

    expected_route = tuple(
        row.site_edge for row in construction.edge_bonds if row.routed
    )
    assert tuple(item[0] for item in observed) == expected_route
    assert len({item[1] for item in observed}) == len(observed)
    for _, _, options in observed:
        assert options["contract"] == "reduce-split"
        assert options["method"] == "svd"
        assert options["cutoff"] == 0.0
        assert options["cutoff_mode"] == "rel"
        assert options["renorm"] is False
        assert options["absorb"] is None
        assert options["smudge"] == 1e-12
        assert options["power"] == 1.0
        assert "propagate_tags" not in options
    assert result.circuit.num_gates == gate_count
    assert result.ledger.routed_edge_order == expected_route
    assert all(
        row.kept_bond_dimension <= 4 for row in result.ledger.split_records
    )


def test_route_order_and_foreign_pepo_or_refactor_factors_are_rejected():
    word = QubitPauliWord.from_labels("XIX")
    circuit, construction = _exact_construction(
        word,
        edges=_PATH3,
        max_bond=4,
    )
    route = tuple(
        row.site_edge for row in construction.edge_bonds if row.routed
    )
    assert len(route) == 2
    with pytest.raises(ValueError, match="order"):
        execute_tree_identity_compression(
            circuit,
            construction_edge_bonds=construction.edge_bonds,
            routing_tree_edges=construction.routing_tree_edges,
            construction_epoch=0,
            shadow_evidence=False,
            routed_edge_order=tuple(reversed(route)),
        )

    routed_index = next(
        index
        for index, row in enumerate(construction.edge_bonds)
        if row.routed
    )
    forged_rows = list(construction.edge_bonds)
    forged = forged_rows[routed_index]
    forged_rows[routed_index] = replace(
        forged,
        routed_rank_product_after=forged.routed_rank_product_after * 2,
        total_bond_growth_product_after=(
            forged.total_bond_growth_product_after * 2
        ),
    )
    with pytest.raises(ValueError, match="foreign"):
        execute_tree_identity_compression(
            circuit,
            construction_edge_bonds=tuple(forged_rows),
            routing_tree_edges=construction.routing_tree_edges,
            construction_epoch=0,
            shadow_evidence=False,
        )

    forged_rows[routed_index] = replace(
        forged,
        refactor_operator_schmidt_factor=2,
        refactor_operator_schmidt_product_after=2,
        total_bond_growth_product_after=(forged.routed_rank_product_after * 2),
    )
    with pytest.raises(ValueError, match="Q=I"):
        execute_tree_identity_compression(
            circuit,
            construction_edge_bonds=tuple(forged_rows),
            routing_tree_edges=construction.routing_tree_edges,
            construction_epoch=0,
            shadow_evidence=False,
        )


def test_split_ledger_corruptions_are_rejected():
    carrier = QuimbPEPSCarrier(
        _strict_circuit(((0, 1),), max_bond=1),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    update = carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XX"),
        np.float64(0.71),
    )
    ledger = update.tree_compression_ledger
    row = ledger.split_records[0]

    with pytest.raises(ValueError, match="cause"):
        replace(row, cause="none")
    with pytest.raises(ValueError, match="cap"):
        replace(row, configured_max_bond=2)
    with pytest.raises(ValueError, match="shadow"):
        replace(row, shadow_pre_split_state_sha256="0" * 64)
    with pytest.raises(ValueError, match="prefix|spectrum|discarded"):
        replace(
            row,
            full_singular_values=(
                row.full_singular_values[0],
                row.full_singular_values[1] * 2,
            ),
        )
    with pytest.raises(ValueError, match="epoch"):
        replace(ledger, construction_epoch_after=3)
    with pytest.raises(ValueError, match="routed-edge order|split records"):
        replace(ledger, routed_edge_order=())


def _atomic_carrier(*, resource_limits=None):
    return QuimbPEPSCarrier(
        _strict_circuit(((0, 1),), max_bond=1),
        resource_limits=resource_limits,
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )


def test_svd_failure_is_atomic(monkeypatch):
    carrier = _atomic_carrier()
    snapshot = _carrier_snapshot(carrier)

    def fail_split(*args, **kwargs):
        raise RuntimeError("forced SVD failure")

    monkeypatch.setattr(
        compression_module,
        "_raw_identity_split",
        fail_split,
    )
    with pytest.raises(RuntimeError, match="SVD"):
        carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("XX"),
            np.float64(0.3),
        )
    _assert_carrier_snapshot(carrier, snapshot)


def test_shadow_prestate_corruption_is_atomic(monkeypatch):
    carrier = _atomic_carrier()
    snapshot = _carrier_snapshot(carrier)
    original_copy = compression_module._independent_circuit_copy
    calls = 0

    def corrupt_second_copy(circuit):
        nonlocal calls
        calls += 1
        out = original_copy(circuit)
        if calls == 1:
            tensor = out._psi.select_tensors(
                out._psi.site_tag(out.sites[0]),
                which="all",
            )[0]
            tensor.modify(
                data=np.ascontiguousarray(
                    tensor.data * np.complex128(1.0001),
                    dtype=np.complex128,
                )
            )
        return out

    monkeypatch.setattr(
        compression_module,
        "_independent_circuit_copy",
        corrupt_second_copy,
    )
    with pytest.raises(ValueError, match="shadow"):
        carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("XX"),
            np.float64(0.3),
        )
    _assert_carrier_snapshot(carrier, snapshot)


def test_compression_ledger_failure_is_atomic(monkeypatch):
    carrier = _atomic_carrier()
    snapshot = _carrier_snapshot(carrier)

    def fail_ledger(**kwargs):
        raise RuntimeError("forced ledger validation failure")

    monkeypatch.setattr(
        compression_module,
        "TreeCompressionLedger",
        fail_ledger,
    )
    with pytest.raises(RuntimeError, match="ledger"):
        carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("XX"),
            np.float64(0.3),
        )
    _assert_carrier_snapshot(carrier, snapshot)


def test_exact_construction_resource_failure_is_atomic():
    carrier = _atomic_carrier(
        resource_limits=GCAPEPSResourceLimits(
            max_predicted_bond_dimension=1,
        )
    )
    snapshot = _carrier_snapshot(carrier)
    with pytest.raises(PEPOResourceError):
        carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("XX"),
            np.float64(0.3),
        )
    _assert_carrier_snapshot(carrier, snapshot)


def _seed_identity_gauges(circuit):
    identity = np.eye(4, dtype=np.complex128)
    for edge in circuit.edges:
        circuit.apply_gates((_raw_gate(identity, edge),))


def test_selected_zero_gauges_are_materialized_not_unrelated_zero():
    circuit = _strict_circuit(_PATH4, max_bond=4)
    _seed_identity_gauges(circuit)
    unrelated_bond = circuit._psi.bond(2, 3)
    assert np.any(circuit.gauges[unrelated_bond] == 0.0)
    carrier = QuimbPEPSCarrier(
        circuit,
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    update = carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XXII"),
        np.float64(0.2),
    )
    row = update.tree_compression_ledger.split_records[0]

    by_position = {item.position: item for item in row.selected_gauges}
    assert by_position["inner"].had_exact_zero is True
    assert by_position["inner"].materialized_into_full_candidate is True
    assert by_position["outer"].had_exact_zero is True
    assert by_position["outer"].materialized_into_full_candidate is True
    assert row.smudge_actually_used is False
    gauges = carrier.gauge_snapshot()
    assert unrelated_bond in gauges
    assert np.any(gauges[unrelated_bond] == 0.0)


def test_positive_near_zero_outer_gauge_is_retained_and_uses_smudge():
    circuit = _strict_circuit(_PATH3, max_bond=4)
    _seed_identity_gauges(circuit)
    outer_bond = circuit._psi.bond(1, 2)
    circuit.gauges[outer_bond] = np.ascontiguousarray(
        (1.0, 1e-15),
        dtype=np.float64,
    )
    carrier = QuimbPEPSCarrier(
        circuit,
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    update = carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XXI"),
        np.float64(0.2),
    )
    row = update.tree_compression_ledger.split_records[0]
    outer = next(
        item for item in row.selected_gauges if item.position == "outer"
    )

    assert outer.had_exact_zero is False
    assert outer.present_after_zero_preprocessing is True
    assert outer.strictly_positive_after_zero_preprocessing is True
    assert row.smudge_actually_used is True
    assert update.tree_compression_ledger.any_smudge_actually_used is True


def test_unknown_option_rejected_and_inherited_options_stripped():
    bad_circuit = _strict_circuit(((0, 1),), max_bond=2)
    bad_circuit.gate_opts["split_method"] = "svd"
    bad = QuimbPEPSCarrier(
        bad_circuit,
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    snapshot = _carrier_snapshot(bad)
    with pytest.raises(ValueError, match="unknown gate_opts.*split_method"):
        bad.apply_pauli_rotation(
            QubitPauliWord.from_labels("XX"),
            np.float64(0.2),
        )
    _assert_carrier_snapshot(bad, snapshot)

    circuit = _strict_circuit(((0, 1),), max_bond=2)
    circuit.gate_opts["contract"] = "deliberately-not-low-level"
    circuit.gate_opts["propagate_tags"] = "deliberately-not-low-level"
    good = QuimbPEPSCarrier(
        circuit,
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    update = good.apply_pauli_rotation(
        QubitPauliWord.from_labels("XX"),
        np.float64(0.2),
    )
    row = update.tree_compression_ledger.split_records[0]
    assert row.stripped_high_level_keys == ("contract", "propagate_tags")
    assert row.low_level_contract == "reduce-split"


@pytest.mark.parametrize(
    "bad_gauge",
    (
        np.asarray((1.0, 0.2), dtype=np.complex128),
        np.asarray((1.0, -0.2), dtype=np.float64),
        np.asarray((1.0, 7.0, 0.2, 9.0), dtype=np.float64)[::2],
    ),
)
def test_promoted_negative_and_noncontiguous_selected_gauges_fail_atomically(
    bad_gauge,
):
    circuit = _strict_circuit(_PATH3, max_bond=4)
    _seed_identity_gauges(circuit)
    outer_bond = circuit._psi.bond(1, 2)
    assert bad_gauge.shape == circuit.gauges[outer_bond].shape
    circuit.gauges[outer_bond] = bad_gauge
    with pytest.raises((TypeError, ValueError)):
        QuimbPEPSCarrier(
            circuit,
            pauli_rotation_strategy="exact_tree_then_native_compress",
            compression_evidence=True,
            contraction_optimize="greedy",
        )

    clean = _strict_circuit(_PATH3, max_bond=4)
    _seed_identity_gauges(clean)
    carrier = QuimbPEPSCarrier(
        clean,
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    owned_outer_bond = carrier._circuit._psi.bond(1, 2)
    carrier._circuit.gauges[owned_outer_bond] = bad_gauge
    gates_before = carrier.num_gates
    revision_before = carrier.residual_revision
    epoch_before = carrier.construction_epoch
    pepo_before = carrier.routed_rank_products
    refactor_before = carrier.refactor_operator_schmidt_products
    gauges_before = carrier.gauge_snapshot()
    with pytest.raises((TypeError, ValueError)):
        carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("XXI"),
            np.float64(0.2),
        )
    assert carrier.num_gates == gates_before
    assert carrier.residual_revision == revision_before
    assert carrier.construction_epoch == epoch_before
    assert carrier.routed_rank_products == pepo_before
    assert carrier.refactor_operator_schmidt_products == refactor_before
    gauges_after = carrier.gauge_snapshot()
    assert set(gauges_after) == set(gauges_before)
    for index in gauges_before:
        assert np.array_equal(gauges_after[index], gauges_before[index])


def _synthetic_construction_rows(circuit, routed_edge):
    rows = []
    for edge in circuit.edges:
        dimension = int(circuit._psi.bond_size(*edge))
        routed = edge == routed_edge
        factor = 2 if routed else 1
        rows.append(
            EdgeBondUpdate(
                site_edge=edge,
                qubit_edge=edge,
                bond_index=circuit._psi.bond(*edge),
                routed=routed,
                state_bond_before=(
                    dimension // factor if routed else dimension
                ),
                operator_bond=factor,
                construction_bound=dimension,
                predicted_state_bond_after=dimension,
                state_bond_after=dimension,
                routed_rank_product_before=1,
                routed_rank_product_after=factor,
                compressed=False,
                gauge_present_before=True,
                gauge_size_before=(
                    dimension // factor if routed else dimension
                ),
                gauge_size_after=dimension,
                pepo_rank_factor=factor,
                total_bond_growth_product_after=factor,
            )
        )
    return tuple(rows)


def test_bond32_synthetic_fixture_has_full_above_32_and_positive_tail():
    num_qubits = 12
    bond_dimensions = (2, 4, 8, 16, 32, 64, 32, 16, 8, 4, 2)
    rng = np.random.default_rng(7)
    arrays = []
    for site in range(num_qubits):
        if site == 0:
            shape = (bond_dimensions[0], 2)
        elif site == num_qubits - 1:
            shape = (bond_dimensions[-1], 2)
        else:
            shape = (
                bond_dimensions[site - 1],
                bond_dimensions[site],
                2,
            )
        array = rng.normal(size=shape) + 1.0j * rng.normal(size=shape)
        arrays.append(np.ascontiguousarray(array, dtype=np.complex128))
    psi0 = qtn.MatrixProductState(arrays, shape="lrp")
    psi0.normalize()
    edges = tuple((site, site + 1) for site in range(num_qubits - 1))
    circuit = qtn.CircuitPEPSSimpleUpdate(
        edges=edges,
        psi0=psi0,
        max_bond=32,
        cutoff=0.0,
        renorm=False,
        gauge_smudge=1e-12,
        equilibrate_every=None,
        gate_opts={
            "cutoff_mode": "rel",
            "method": "svd",
            "absorb": None,
            "power": 1.0,
        },
        dtype="complex128",
    )
    routed_edge = (5, 6)
    rows = _synthetic_construction_rows(circuit, routed_edge)
    assert circuit._psi.bond_size(*routed_edge) == 64

    result = execute_tree_identity_compression(
        circuit,
        construction_edge_bonds=rows,
        routing_tree_edges=(routed_edge,),
        construction_epoch=0,
        shadow_evidence=True,
    )
    row = result.ledger.split_records[0]

    assert circuit._psi.bond_size(*routed_edge) == 64
    assert row.exact_precompression_bond == 64
    assert row.full_bond_dimension > 32
    assert row.kept_bond_dimension == 32
    assert row.configured_max_bond == 32
    assert row.cause == "max_bond"
    assert row.discarded_squared_weight > 1e-12
    assert row.positive_discarded_weight is True
    assert result.ledger.positive_discarded_event_count == 1
    assert result.circuit._psi.bond_size(*routed_edge) == 32
    assert (
        max(
            result.circuit._psi.bond_size(*edge)
            for edge in result.circuit.edges
        )
        == 32
    )


def test_stage_span_factory_records_frozen_internal_stage_tree():
    carrier = QuimbPEPSCarrier(
        _strict_circuit(_PATH3, max_bond=4),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        contraction_optimize="greedy",
    )
    trace = []

    @contextmanager
    def span(stage_name):
        trace.append(("enter", stage_name))
        try:
            yield
        finally:
            trace.append(("exit", stage_name))

    carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XIX"),
        np.float64(0.31),
        span_factory=span,
    )

    assert trace == [
        ("enter", "route_planning"),
        ("exit", "route_planning"),
        ("enter", "exact_PEPO_lowering"),
        ("exit", "exact_PEPO_lowering"),
        ("enter", "construction_validation"),
        ("exit", "construction_validation"),
        ("enter", "dense_operator_action_validation"),
        ("exit", "dense_operator_action_validation"),
        ("enter", "native_identity_compression"),
        ("enter", "native_compression_split:0"),
        ("exit", "native_compression_split:0"),
        ("enter", "native_compression_split:1"),
        ("exit", "native_compression_split:1"),
        ("exit", "native_identity_compression"),
        ("enter", "compression_validation"),
        ("exit", "compression_validation"),
        ("enter", "candidate_commit"),
        ("exit", "candidate_commit"),
    ]


def test_state_forwards_stage_span_factory_to_tree_compression():
    carrier = QuimbPEPSCarrier(
        _strict_circuit(((0, 1),), max_bond=2),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        contraction_optimize="greedy",
    )
    state = GCAPEPSState(StimCliffordFrame(2), carrier)
    seen = []

    @contextmanager
    def span(stage_name):
        seen.append(stage_name)
        yield

    state.apply_pauli_rotation(
        QubitPauliWord.from_labels("XX"),
        np.float64(0.29),
        span_factory=span,
    )

    assert seen == [
        "signed_pullback",
        "route_planning",
        "exact_PEPO_lowering",
        "construction_validation",
        "dense_operator_action_validation",
        "native_identity_compression",
        "native_compression_split:0",
        "compression_validation",
        "candidate_commit",
    ]


def test_evidence_mode_nests_one_shadow_replay_in_each_split():
    carrier = QuimbPEPSCarrier(
        _strict_circuit(_PATH3, max_bond=4),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=True,
        contraction_optimize="greedy",
    )
    seen = []

    @contextmanager
    def span(stage_name):
        seen.append(stage_name)
        yield

    carrier.apply_pauli_rotation(
        QubitPauliWord.from_labels("XIX"),
        np.float64(0.31),
        span_factory=span,
    )

    native_tree = [
        name
        for name in seen
        if name.startswith("native_")
        or name.startswith("uncapped_shadow_replay:")
    ]
    assert native_tree == [
        "native_identity_compression",
        "native_compression_split:0",
        "uncapped_shadow_replay:0",
        "native_compression_split:1",
        "uncapped_shadow_replay:1",
    ]


def test_clifford_state_update_emits_frame_composition_span():
    carrier = QuimbPEPSCarrier(_strict_circuit(((0, 1),)))
    state = GCAPEPSState(StimCliffordFrame(2), carrier)
    seen = []

    @contextmanager
    def span(stage_name):
        seen.append(stage_name)
        yield

    state.apply_clifford(
        stim.Circuit("H 0\nCX 0 1"),
        span_factory=span,
    )

    assert seen == ["frame_composition"]


def test_span_exit_failure_before_commit_is_atomic():
    carrier = QuimbPEPSCarrier(
        _strict_circuit(((0, 1),), max_bond=2),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        contraction_optimize="greedy",
    )
    snapshot = _carrier_snapshot(carrier)

    @contextmanager
    def span(stage_name):
        yield
        if stage_name == "candidate_commit":
            raise RuntimeError("timing sink failed")

    with pytest.raises(RuntimeError, match="timing sink failed"):
        carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("XX"),
            np.float64(0.29),
            span_factory=span,
        )

    _assert_carrier_snapshot(carrier, snapshot)


def test_noncallable_span_factory_is_rejected_atomically():
    carrier = QuimbPEPSCarrier(
        _strict_circuit(((0, 1),), max_bond=2),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        contraction_optimize="greedy",
    )
    snapshot = _carrier_snapshot(carrier)

    with pytest.raises(TypeError, match="span_factory"):
        carrier.apply_pauli_rotation(
            QubitPauliWord.from_labels("XX"),
            np.float64(0.29),
            span_factory=object(),
        )

    _assert_carrier_snapshot(carrier, snapshot)
