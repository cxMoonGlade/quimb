from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import quimb.tensor as qtn
from quimb.tensor.circuit.gates import Gate
from quimb.experimental.gcapeps import (
    QubitPauliWord,
    compile_native_pauli_rotation,
    execute_native_pauli_rotation,
)


_ATOL = 1e-12
_A = 4.0 / 5.0
_B = 3.0 / 5.0
_ANGLE = np.float64(np.pi / 3.0)


def _as_raw_gate(matrix, sites):
    matrix = np.ascontiguousarray(matrix, dtype=np.complex128)
    return Gate.from_raw(matrix, qubits=tuple(sites))


def _pilot_circuit(*, max_bond, cutoff):
    circuit = qtn.CircuitPEPSSimpleUpdate(
        edges=((0, 1),),
        max_bond=max_bond,
        cutoff=cutoff,
        renorm=False,
        gauge_smudge=0.0,
        equilibrate_every=None,
        gate_opts={
            "cutoff_mode": "rel",
            "method": "svd",
        },
        dtype="complex128",
    )
    preparation = np.asarray(
        (
            (_A, -_B),
            (_B, _A),
        ),
        dtype=np.complex128,
    )
    circuit.apply_gates((_as_raw_gate(preparation, (0,)),))
    return circuit


def _pilot_plan():
    return compile_native_pauli_rotation(
        QubitPauliWord.from_labels("ZZ"),
        _ANGLE,
        site_order=(0, 1),
        graph_edges=((0, 1),),
    )


def _dense_state(circuit):
    psi = circuit.psi
    physical_inds = (psi.site_ind(0), psi.site_ind(1))
    return np.asarray(
        psi.to_dense(
            physical_inds,
            to_qarray=False,
            to_ket=False,
            optimize="greedy",
        ),
        dtype=np.complex128,
    ).reshape(-1)


def _literal_uzz():
    u = np.exp(-0.5j * _ANGLE)
    return np.diag((u, np.conjugate(u), np.conjugate(u), u)).astype(
        np.complex128
    )


def _expected_vectors():
    u = np.exp(-0.5j * _ANGLE)
    exact = np.asarray(
        (_A * u, 0.0, _B * np.conjugate(u), 0.0),
        dtype=np.complex128,
    )
    capped = np.asarray(
        (_A * u, 0.0, 0.0, 0.0),
        dtype=np.complex128,
    )
    return exact, capped


def _metrics(reference, candidate):
    reference = np.asarray(reference, dtype=np.complex128).reshape(-1)
    candidate = np.asarray(candidate, dtype=np.complex128).reshape(-1)
    difference = reference - candidate
    reference_norm = float(np.linalg.norm(reference))
    candidate_norm = float(np.linalg.norm(candidate))
    fidelity = float(
        abs(np.vdot(reference, candidate)) ** 2
        / (
            np.vdot(reference, reference).real
            * np.vdot(candidate, candidate).real
        )
    )
    return {
        "candidate_norm": candidate_norm,
        "candidate_norm_squared": candidate_norm**2,
        "d2": float(np.linalg.norm(difference)),
        "dinf": float(np.max(np.abs(difference))),
        "relative_norm_error": abs(reference_norm - candidate_norm)
        / reference_norm,
        "fidelity": fidelity,
    }


def _first_split(result):
    assert result.ledger.two_site_step_count == 2
    assert len(result.ledger.split_records) == 2
    return result.ledger.split_records[0]


def test_pilot_native_uncapped_is_exact_and_discards_no_positive_weight():
    circuit = _pilot_circuit(max_bond=None, cutoff=0.0)
    before = _dense_state(circuit).copy()

    result = execute_native_pauli_rotation(circuit, _pilot_plan())
    exact, _ = _expected_vectors()
    first = _first_split(result)

    assert_allclose(_dense_state(circuit), before, atol=0.0)
    assert_allclose(_dense_state(result.circuit), exact, atol=_ATOL)
    assert_allclose(
        first.full_singular_values,
        (_A, _B),
        atol=_ATOL,
    )
    assert first.configured_max_bond is None
    assert first.configured_cutoff == 0.0
    assert first.cause == "none"
    assert first.actual_keep == 2
    assert first.positive_discarded_weight is False
    assert first.discarded_squared_weight == pytest.approx(0.0, abs=_ATOL)
    assert result.ledger.positive_discarded_event_count == 0
    assert result.ledger.not_a_global_error_bound is True


def test_pilot_cap_one_really_discards_tail_and_matches_exact_raw_metrics():
    result = execute_native_pauli_rotation(
        _pilot_circuit(max_bond=1, cutoff=0.0),
        _pilot_plan(),
    )
    exact, capped = _expected_vectors()
    got = _dense_state(result.circuit)
    first = _first_split(result)
    metrics = _metrics(exact, got)

    assert_allclose(got, capped, rtol=0.0, atol=_ATOL)
    assert first.configured_max_bond == 1
    assert first.configured_cutoff == 0.0
    assert first.full_singular_values == pytest.approx(
        (_A, _B),
        abs=_ATOL,
    )
    assert first.kept_singular_values == pytest.approx((_A,), abs=_ATOL)
    assert first.keep_by_cutoff == 2
    assert first.keep_by_cap == 1
    assert first.actual_keep == 1
    assert first.cause == "max_bond"
    assert first.dimension_reduced is True
    assert first.positive_discarded_weight is True
    assert first.pre_split_weight == pytest.approx(1.0, abs=_ATOL)
    assert first.discarded_squared_weight == pytest.approx(
        9.0 / 25.0,
        abs=_ATOL,
    )
    assert first.discarded_fraction == pytest.approx(9.0 / 25.0, abs=_ATOL)
    assert first.not_a_global_error_bound is True
    assert result.ledger.positive_discarded_event_count == 1

    assert metrics["candidate_norm"] == pytest.approx(4.0 / 5.0, abs=_ATOL)
    assert metrics["candidate_norm_squared"] == pytest.approx(
        16.0 / 25.0,
        abs=_ATOL,
    )
    assert metrics["d2"] == pytest.approx(3.0 / 5.0, abs=_ATOL)
    assert metrics["dinf"] == pytest.approx(3.0 / 5.0, abs=_ATOL)
    assert metrics["relative_norm_error"] == pytest.approx(
        1.0 / 5.0,
        abs=_ATOL,
    )
    assert metrics["fidelity"] == pytest.approx(16.0 / 25.0, abs=_ATOL)


def test_pilot_high_cap_discards_no_positive_tail_and_remains_exact():
    result = execute_native_pauli_rotation(
        _pilot_circuit(max_bond=2, cutoff=0.0),
        _pilot_plan(),
    )
    exact, _ = _expected_vectors()
    first = _first_split(result)

    assert_allclose(_dense_state(result.circuit), exact, atol=_ATOL)
    assert first.keep_by_cap == 2
    assert first.actual_keep == 2
    assert first.cause == "none"
    assert first.positive_discarded_weight is False
    assert first.discarded_squared_weight == pytest.approx(0.0, abs=_ATOL)
    assert result.ledger.positive_discarded_event_count == 0


def test_direct_final_uzz_with_cap_one_is_exact_and_has_zero_physical_tail():
    circuit = _pilot_circuit(max_bond=1, cutoff=0.0)
    circuit.apply_gates((_as_raw_gate(_literal_uzz(), (0, 1)),))
    got = _dense_state(circuit)
    exact, _ = _expected_vectors()

    assert_allclose(got, exact, atol=_ATOL)
    singular_values = np.linalg.svd(exact.reshape(2, 2), compute_uv=False)
    assert singular_values[0] == pytest.approx(1.0, abs=_ATOL)
    assert float(np.sum(singular_values[1:] ** 2)) == pytest.approx(
        0.0,
        abs=_ATOL,
    )
    assert circuit.psi.max_bond() == 1


@pytest.mark.parametrize(
    ("cutoff", "expected_cause", "lossy"),
    (
        (0.7, "none", False),
        (0.8, "cutoff", True),
    ),
)
def test_relative_cutoff_controls_distinguish_inert_and_cutoff_only_loss(
    cutoff,
    expected_cause,
    lossy,
):
    result = execute_native_pauli_rotation(
        _pilot_circuit(max_bond=None, cutoff=cutoff),
        _pilot_plan(),
    )
    exact, capped = _expected_vectors()
    first = _first_split(result)

    expected = capped if lossy else exact
    assert_allclose(_dense_state(result.circuit), expected, atol=_ATOL)
    assert first.configured_max_bond is None
    assert first.configured_cutoff == pytest.approx(cutoff, abs=0.0)
    assert first.cause == expected_cause
    assert first.keep_by_cap == 2
    assert first.keep_by_cutoff == (1 if lossy else 2)
    assert first.actual_keep == (1 if lossy else 2)
    assert first.positive_discarded_weight is lossy
    assert result.ledger.positive_discarded_event_count == int(lossy)
    if lossy:
        cap_result = execute_native_pauli_rotation(
            _pilot_circuit(max_bond=1, cutoff=0.0),
            _pilot_plan(),
        )
        assert_allclose(
            _dense_state(result.circuit),
            _dense_state(cap_result.circuit),
            atol=_ATOL,
        )


def test_execution_result_rejects_self_consistent_forged_ledger_role():
    result = execute_native_pauli_rotation(
        _pilot_circuit(max_bond=1, cutoff=0.0),
        _pilot_plan(),
    )
    first, *remaining = result.ledger.split_records
    forged_first = replace(
        first,
        gate_role=first.gate_role + "_forged",
    )
    forged_ledger = replace(
        result.ledger,
        split_records=(forged_first, *remaining),
    )

    assert forged_ledger.positive_discarded_event_count == (
        result.ledger.positive_discarded_event_count
    )
    assert forged_ledger.plan_digest_sha256 == result.plan_digest_sha256
    with pytest.raises(ValueError, match="role disagrees"):
        replace(result, ledger=forged_ledger)


def test_split_and_ledger_reject_forged_cause_config_and_spectrum():
    result = execute_native_pauli_rotation(
        _pilot_circuit(max_bond=1, cutoff=0.0),
        _pilot_plan(),
    )
    first = _first_split(result)

    corruptions = (
        {"cause": "cutoff"},
        {"configured_max_bond": None},
        {"full_singular_values": (_A, 0.0)},
    )
    for changes in corruptions:
        with pytest.raises(ValueError):
            replace(first, **changes)

    with pytest.raises(ValueError):
        replace(
            result.ledger,
            positive_discarded_event_count=0,
        )
