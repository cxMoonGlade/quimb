"""Explicit live Stim--SDIM differential for the GCAPEPS qubit frame.

This file is deliberately not named ``test_*.py``. Run it explicitly in the
isolated ``gcapeps-sdim`` environment. SDIM is a required import here: absence,
an incompatible version, or a partial installation is a test failure.
"""

from importlib import metadata
from itertools import product

import pytest
import sdim
import stim

from quimb.experimental.gcapeps import (
    QubitPauliWord,
    SdimCliffordFrame,
    StimCliffordFrame,
    sdim_backend_status,
)


_PAULI_PHASES = (1.0 + 0.0j, -1.0 + 0.0j, 1.0j, -1.0j)

_ALL_GATE_PREFIXES = (
    "I 0",
    "H 0",
    "S 1",
    "S_DAG 2",
    "X 2",
    "Y 1",
    "Z 0",
    "CX 0 1",
    "CZ 1 2",
    "SWAP 0 2",
    "H 2",
    "CX 2 1",
)

_PULLBACK_PREFIXES = {
    1: ("H 0", "S 0"),
    2: ("H 0", "S 1", "CX 0 1", "S_DAG 0"),
    3: ("H 0", "S 1", "CX 0 1", "CZ 1 2", "SWAP 0 2", "H 2"),
}


def _frame_pair(num_qubits):
    return StimCliffordFrame(num_qubits), SdimCliffordFrame(num_qubits)


def _apply_and_compare_prefixes(num_qubits, prefixes):
    stim_frame, sdim_frame = _frame_pair(num_qubits)
    assert sdim_frame.as_stim_tableau() == stim_frame.as_stim_tableau()
    for prefix in prefixes:
        operation = stim.Circuit(prefix)
        stim_frame.apply_clifford(operation)
        sdim_frame.apply_clifford(operation)
        assert sdim_frame.as_stim_tableau() == stim_frame.as_stim_tableau()
        assert sdim_frame.revision == stim_frame.revision
    return stim_frame, sdim_frame


def _all_signed_paulis(num_qubits):
    for codes in product(range(4), repeat=num_qubits):
        for phase in _PAULI_PHASES:
            yield QubitPauliWord(codes, phase=phase)


def test_live_sdim_backend_is_exactly_the_inspected_version():
    assert metadata.version("sdim") == "1.3.3"
    assert hasattr(sdim, "ExtendedTableau")

    status = sdim_backend_status()
    assert status.available
    assert status.version == "1.3.3"


def test_frozen_gate_prefixes_match_complete_signed_tableau():
    stim_frame, sdim_frame = _apply_and_compare_prefixes(
        3,
        _ALL_GATE_PREFIXES,
    )
    assert sdim_frame.backend_name == "sdim-1.3.3-qubit-bridge"
    assert stim_frame.backend_name == "stim-1.16.0"


@pytest.mark.parametrize("num_qubits", (1, 2, 3))
def test_all_small_signed_pauli_pullbacks_match(num_qubits):
    stim_frame, sdim_frame = _apply_and_compare_prefixes(
        num_qubits,
        _PULLBACK_PREFIXES[num_qubits],
    )

    for word in _all_signed_paulis(num_qubits):
        sdim_pulled = sdim_frame.pullback_pauli(word)
        stim_pulled = stim_frame.pullback_pauli(word)
        assert sdim_pulled == stim_pulled


def test_frame_copies_are_isolated_and_remain_differential():
    stim_frame, sdim_frame = _apply_and_compare_prefixes(
        2,
        ("H 0", "CX 0 1"),
    )
    stim_before = stim_frame.as_stim_tableau()
    sdim_before = sdim_frame.as_stim_tableau()
    stim_revision = stim_frame.revision
    sdim_revision = sdim_frame.revision

    stim_copy = stim_frame.copy()
    sdim_copy = sdim_frame.copy()
    operation = stim.Circuit("S_DAG 1")
    stim_copy.apply_clifford(operation)
    sdim_copy.apply_clifford(operation)

    assert stim_frame.as_stim_tableau() == stim_before
    assert sdim_frame.as_stim_tableau() == sdim_before
    assert stim_frame.revision == stim_revision
    assert sdim_frame.revision == sdim_revision
    assert sdim_copy.as_stim_tableau() == stim_copy.as_stim_tableau()
    assert sdim_copy.revision == stim_copy.revision == stim_revision + 1


@pytest.mark.parametrize(
    "invalid_operation",
    (
        "M 0",
        "SQRT_X 0",
        "H 2",
    ),
)
def test_sdim_rejection_is_atomic(invalid_operation):
    frame = SdimCliffordFrame(2)
    frame.apply_clifford(stim.Circuit("H 0\nCX 0 1"))
    before = frame.as_stim_tableau()
    revision_before = frame.revision

    with pytest.raises(ValueError):
        frame.apply_clifford(stim.Circuit(invalid_operation))

    assert frame.as_stim_tableau() == before
    assert frame.revision == revision_before
