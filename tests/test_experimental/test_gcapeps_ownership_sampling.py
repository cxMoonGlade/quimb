import gc
import weakref

import numpy as np
import pytest
import stim

import quimb.experimental.gcapeps.carrier as carrier_module
import quimb.experimental.gcapeps.compression as compression_module
import quimb.experimental.gcapeps.state as state_module
import quimb.tensor as qtn
from quimb.experimental.gcapeps import (
    GCAPEPSState,
    OwnershipEventMetadata,
    QubitPauliWord,
    QuimbPEPSCarrier,
    StimCliffordFrame,
)


def _strict_circuit(*, max_bond=2):
    return qtn.CircuitPEPSSimpleUpdate(
        edges=((0, 1),),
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


def _state(*, evidence):
    carrier = QuimbPEPSCarrier(
        _strict_circuit(),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=evidence,
        contraction_optimize="greedy",
    )
    return GCAPEPSState(StimCliffordFrame(2), carrier)


def _apply(state, callback=None):
    return state.apply_pauli_rotation(
        QubitPauliWord.from_labels("XX"),
        np.float64(0.29),
        ownership_callback=callback,
    )


def _state_snapshot(state):
    carrier = state.carrier
    return {
        "vector": carrier.state_vector(),
        "events": state.events,
        "round_index": state.round_index,
        "carrier_revision": carrier.residual_revision,
        "frame_revision": state.frame.revision,
    }


def _assert_state_snapshot(state, snapshot):
    carrier = state.carrier
    assert np.array_equal(carrier.state_vector(), snapshot["vector"])
    assert state.events == snapshot["events"]
    assert state.round_index == snapshot["round_index"]
    assert carrier.residual_revision == snapshot["carrier_revision"]
    assert state.frame.revision == snapshot["frame_revision"]


def test_state_ownership_callback_emits_exact_lifecycle_and_root_identities():
    state = _state(evidence=True)
    trace = []
    root_ids = []

    def sample(event, roots, metadata):
        assert isinstance(roots, tuple)
        assert isinstance(metadata, OwnershipEventMetadata)
        assert len(roots) == len(metadata.root_roles)
        trace.append((event, metadata.checkpoint, metadata.evidence_only))
        root_ids.append(
            {role: id(root) for role, root in zip(metadata.root_roles, roots)}
        )

    _apply(state, sample)

    assert trace == [
        ("sample", "pre_signed_pullback", False),
        ("sample", "post_signed_pullback", False),
        ("acquire", "outer_carrier_copy", False),
        ("sample", "outer_carrier_copy", False),
        ("sample", "pre_route_planning", False),
        ("sample", "post_route_planning", False),
        ("sample", "pre_exact_pepo_lowering", False),
        ("acquire", "inner_candidate_copy", False),
        ("sample", "inner_candidate_copy", False),
        ("sample", "post_exact_pepo_lowering", False),
        ("sample", "pre_construction_validation", False),
        ("sample", "post_construction_validation", False),
        ("sample", "pre_dense_operator_action_validation", False),
        ("sample", "dense_before_vector_materialized", False),
        ("sample", "dense_before_vector_pre_release", False),
        ("sample", "post_dense_operator_action_validation", False),
        ("sample", "pre_native_identity_compression", False),
        ("sample", "pre_native_compression_split", False),
        ("acquire", "shadow_copy", True),
        ("sample", "shadow_copy", True),
        ("sample", "shadow_post_replay", True),
        ("sample", "shadow_pre_release", True),
        ("release", "shadow_release", True),
        ("sample", "post_native_compression_split", False),
        ("sample", "post_native_identity_compression", False),
        ("sample", "pre_compression_validation", False),
        ("sample", "post_compression_validation", False),
        ("sample", "pre_carrier_commit", False),
        ("sample", "post_carrier_commit", False),
        ("release", "carrier_predecessor_release", False),
        ("sample", "pre_state_commit", False),
        ("sample", "post_state_commit", False),
        ("release", "state_predecessor_release", False),
    ]
    roots_by_checkpoint = {
        (event, checkpoint): roots
        for (event, checkpoint, _), roots in zip(trace, root_ids)
    }
    outer_candidate_id = roots_by_checkpoint[
        ("acquire", "outer_carrier_copy")
    ]["state_carrier_candidate"]
    inner_copy = roots_by_checkpoint[("acquire", "inner_candidate_copy")]
    assert inner_copy["carrier_candidate"] == outer_candidate_id
    exact_candidate_id = inner_copy["exact_construction_candidate"]
    for checkpoint in (
        "post_exact_pepo_lowering",
        "post_native_identity_compression",
        "post_compression_validation",
        "pre_carrier_commit",
    ):
        assert (
            roots_by_checkpoint[("sample", checkpoint)][
                "exact_construction_candidate"
            ]
            == exact_candidate_id
        )
    shadow_id = roots_by_checkpoint[("acquire", "shadow_copy")][
        "evidence_shadow"
    ]
    assert shadow_id != exact_candidate_id
    assert (
        roots_by_checkpoint[("sample", "shadow_pre_release")][
            "evidence_shadow"
        ]
        == shadow_id
    )
    assert (
        "evidence_shadow"
        not in roots_by_checkpoint[("release", "shadow_release")]
    )


def test_shadow_lifecycle_is_evidence_only_and_released():
    no_shadow_trace = []
    _apply(
        _state(evidence=False),
        lambda event, roots, metadata: no_shadow_trace.append(
            (event, metadata.checkpoint)
        ),
    )
    assert all("shadow" not in checkpoint for _, checkpoint in no_shadow_trace)

    shadow_refs = []
    predecessor_refs = []

    def sample(_event, roots, metadata):
        by_role = dict(zip(metadata.root_roles, roots))
        if "evidence_shadow" in by_role:
            ref = weakref.ref(by_role["evidence_shadow"])
            if all(existing() is not ref() for existing in shadow_refs):
                shadow_refs.append(ref)
        if metadata.checkpoint == "pre_state_commit":
            predecessor_refs.append(
                weakref.ref(by_role["state_committed_carrier"])
            )

    state = _state(evidence=True)
    _apply(state, sample)
    gc.collect()
    assert len(shadow_refs) == 1
    assert shadow_refs[0]() is None
    assert len(predecessor_refs) == 1
    assert predecessor_refs[0]() is None


def test_default_performance_path_never_enters_ownership_emitter(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("ownership emitter entered without a callback")

    monkeypatch.setattr(
        carrier_module,
        "_emit_ownership_event",
        forbidden,
    )
    monkeypatch.setattr(
        compression_module,
        "_emit_ownership_event",
        forbidden,
    )
    monkeypatch.setattr(
        state_module,
        "_emit_ownership_event",
        forbidden,
    )
    _apply(_state(evidence=False))


@pytest.mark.parametrize(
    "failing_checkpoint",
    ("post_carrier_commit", "post_state_commit"),
)
def test_callback_failure_rolls_back_the_public_state(failing_checkpoint):
    state = _state(evidence=True)
    snapshot = _state_snapshot(state)

    def fail(_event, _roots, metadata):
        if metadata.checkpoint == failing_checkpoint:
            raise RuntimeError("ownership sampler failed")

    with pytest.raises(RuntimeError, match="ownership sampler failed"):
        _apply(state, fail)

    _assert_state_snapshot(state, snapshot)


def test_sampling_uses_owned_roots_without_public_circuit_snapshots(
    monkeypatch,
):
    def forbidden(_self):
        raise AssertionError("public circuit snapshot path was used")

    monkeypatch.setattr(
        QuimbPEPSCarrier,
        "circuit",
        property(forbidden),
    )
    trace = []

    def sample(event, roots, metadata):
        assert isinstance(roots, tuple)
        trace.append((event, metadata.checkpoint))

    _apply(_state(evidence=True), sample)
    assert trace[-1] == ("release", "state_predecessor_release")


def test_clifford_frame_candidate_has_a_complete_atomic_lifecycle():
    state = _state(evidence=False)
    trace = []
    root_ids = []

    def sample(event, roots, metadata):
        trace.append((event, metadata.checkpoint))
        root_ids.append(
            {role: id(root) for role, root in zip(metadata.root_roles, roots)}
        )

    state.apply_clifford(
        stim.Circuit("H 0"),
        ownership_callback=sample,
    )

    assert trace == [
        ("acquire", "frame_candidate_copy"),
        ("sample", "frame_candidate_copy"),
        ("sample", "pre_frame_composition"),
        ("sample", "post_frame_composition"),
        ("sample", "pre_frame_commit"),
        ("sample", "post_frame_commit"),
        ("release", "frame_predecessor_release"),
    ]
    candidate_id = root_ids[0]["frame_candidate"]
    for index in (1, 2, 3, 4):
        assert root_ids[index]["frame_candidate"] == candidate_id
    assert "frame_predecessor" not in root_ids[6]

    snapshot = _state_snapshot(state)

    def fail(_event, _roots, metadata):
        if metadata.checkpoint == "post_frame_commit":
            raise RuntimeError("frame ownership sampler failed")

    with pytest.raises(RuntimeError, match="frame ownership sampler failed"):
        state.apply_clifford(
            stim.Circuit("S 1"),
            ownership_callback=fail,
        )
    _assert_state_snapshot(state, snapshot)


def test_one_site_pullback_samples_its_inner_candidate_copy():
    state = _state(evidence=False)
    trace = []
    root_ids = []

    def sample(event, roots, metadata):
        trace.append((event, metadata.checkpoint))
        root_ids.append(
            {role: id(root) for role, root in zip(metadata.root_roles, roots)}
        )

    state.apply_pauli_rotation(
        QubitPauliWord.from_labels("XI"),
        np.float64(0.17),
        ownership_callback=sample,
    )

    assert trace == [
        ("sample", "pre_signed_pullback"),
        ("sample", "post_signed_pullback"),
        ("acquire", "outer_carrier_copy"),
        ("sample", "outer_carrier_copy"),
        ("sample", "literal_lift_materialized"),
        ("acquire", "inner_candidate_copy"),
        ("sample", "inner_candidate_copy"),
        ("sample", "pre_one_site_absorption"),
        ("sample", "post_one_site_absorption"),
        ("sample", "post_lowering"),
        ("sample", "literal_lift_pre_release"),
        ("sample", "pre_carrier_commit"),
        ("sample", "post_carrier_commit"),
        ("release", "carrier_predecessor_release"),
        ("sample", "pre_state_commit"),
        ("sample", "post_state_commit"),
        ("release", "state_predecessor_release"),
    ]
    roots_by_checkpoint = {
        (event, checkpoint): roots
        for (event, checkpoint), roots in zip(trace, root_ids)
    }
    inner_copy = roots_by_checkpoint[("acquire", "inner_candidate_copy")]
    candidate_id = inner_copy["exact_construction_candidate"]
    matrix_id = roots_by_checkpoint[("sample", "literal_lift_materialized")][
        "literal_lift_array"
    ]
    assert inner_copy["literal_lift_array"] == matrix_id
    for checkpoint in (
        "post_one_site_absorption",
        "post_lowering",
        "literal_lift_pre_release",
        "pre_carrier_commit",
    ):
        assert (
            roots_by_checkpoint[("sample", checkpoint)][
                "exact_construction_candidate"
            ]
            == candidate_id
        )
    assert (
        roots_by_checkpoint[("sample", "literal_lift_pre_release")][
            "literal_lift_array"
        ]
        == matrix_id
    )


def test_uncapped_validation_vectors_have_materialize_and_release_hooks():
    carrier = QuimbPEPSCarrier(
        _strict_circuit(max_bond=None),
        pauli_rotation_strategy="exact_tree_then_native_compress",
        compression_evidence=False,
        contraction_optimize="greedy",
    )
    state = GCAPEPSState(StimCliffordFrame(2), carrier)
    roots_by_checkpoint = {}

    def sample(event, roots, metadata):
        roots_by_checkpoint[(event, metadata.checkpoint)] = {
            role: id(root) for role, root in zip(metadata.root_roles, roots)
        }

    _apply(state, sample)

    dense_materialized = roots_by_checkpoint[
        ("sample", "dense_before_vector_materialized")
    ]
    dense_pre_release = roots_by_checkpoint[
        ("sample", "dense_before_vector_pre_release")
    ]
    assert (
        dense_materialized["dense_before_validation_vector"]
        == (dense_pre_release["dense_before_validation_vector"])
    )

    vector_materialized = roots_by_checkpoint[
        ("sample", "untruncated_vector_materialized")
    ]
    compressed_materialized = roots_by_checkpoint[
        ("sample", "compressed_vector_materialized")
    ]
    difference_materialized = roots_by_checkpoint[
        ("sample", "compression_difference_materialized")
    ]
    vectors_pre_release = roots_by_checkpoint[
        ("sample", "compression_vectors_pre_release")
    ]
    assert (
        vector_materialized["untruncated_validation_vector"]
        == (vectors_pre_release["untruncated_validation_vector"])
    )
    assert (
        compressed_materialized["compressed_validation_vector"]
        == (vectors_pre_release["compressed_validation_vector"])
    )
    assert (
        difference_materialized["compression_validation_difference"]
        == (vectors_pre_release["compression_validation_difference"])
    )
    post_validation = roots_by_checkpoint[
        ("sample", "post_compression_validation")
    ]
    for role in (
        "untruncated_validation_vector",
        "compressed_validation_vector",
        "compression_validation_difference",
    ):
        assert role not in post_validation
