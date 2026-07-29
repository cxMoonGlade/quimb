"""Graph-local native gates for Hermitian GCAPEPS Pauli rotations.

This module deliberately supports one operation only: compiling a Hermitian
signed-Pauli rotation into raw one- and two-site gates accepted by
``CircuitPEPSSimpleUpdate``. Every two-site split is replayed from the owned
pre-state without truncation so that the configured cause and discarded local
singular-value tail can be recorded.

The tail is a local simple-update diagnostic. It is not a whole-state,
measurement, Record, or accumulated-error bound.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import numbers
from dataclasses import dataclass

import numpy as np

from ...tensor.circuit.gates import Gate
from ...tensor.circuit.peps import CircuitPEPSSimpleUpdate
from ._numerics import NUMERICAL_TOLERANCE, finite_float64_scalar
from .pauli import QubitPauliWord
from .pepo import validate_numpy_complex128_peps
from .routing import deterministic_routing_tree


_COMPILER_REVISION = "gcapeps_native_pauli_rotation.v1"
_COMPLEX128 = np.dtype(np.complex128)
_FLOAT64 = np.dtype(np.float64)
_CAUSES = frozenset(("none", "max_bond", "cutoff", "both"))
_GATE_KINDS = frozenset(("H", "S_DAG", "S", "SWAP", "CX", "RZ"))


def _require_nonnegative_integer(value, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    checked = int(value)
    if checked < 0:
        raise ValueError(f"{name} must be nonnegative")
    return checked


def _require_positive_integer_or_none(value, *, name: str) -> int | None:
    if value is None:
        return None
    checked = _require_nonnegative_integer(value, name=name)
    if checked == 0:
        raise ValueError(f"{name} must be positive or None")
    return checked


def _require_bool(value, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


def _require_nonempty_string(value, *, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value:
        raise ValueError(f"{name} must be nonempty")
    return value


def _require_hashable(value, *, name: str):
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be hashable") from exc
    return value


def _require_sha256(value, *, name: str) -> str:
    checked = _require_nonempty_string(value, name=name)
    if len(checked) != 64:
        raise ValueError(f"{name} must contain 64 lowercase hex characters")
    if checked != checked.lower():
        raise ValueError(f"{name} must contain lowercase hex characters")
    try:
        bytes.fromhex(checked)
    except ValueError as exc:
        raise ValueError(
            f"{name} must contain hexadecimal characters"
        ) from exc
    return checked


def _require_edge(value, *, name: str) -> tuple[object, object]:
    edge = tuple(value)
    if len(edge) != 2:
        raise ValueError(f"{name} must have exactly two endpoints")
    left = _require_hashable(edge[0], name=f"{name}[0]")
    right = _require_hashable(edge[1], name=f"{name}[1]")
    if left == right:
        raise ValueError(f"{name} cannot be a self-edge")
    return (left, right)


def _float_matches(observed: float, expected: float) -> bool:
    scale = max(1.0, abs(expected))
    return abs(observed - expected) <= NUMERICAL_TOLERANCE * scale


def _matrix_sha256(matrix: np.ndarray) -> str:
    if not isinstance(matrix, np.ndarray):
        raise TypeError("gate matrix must be a NumPy array")
    if matrix.dtype != _COMPLEX128:
        raise TypeError("gate matrix dtype must be complex128")
    if not matrix.flags.c_contiguous:
        raise ValueError("gate matrix must be C-contiguous")
    if not np.isfinite(matrix).all():
        raise ValueError("gate matrix contains a non-finite value")
    return hashlib.sha256(matrix.tobytes(order="C")).hexdigest()


def _constant_matrix(gate_kind: str) -> np.ndarray:
    if gate_kind == "H":
        value = np.asarray(
            [[1.0, 1.0], [1.0, -1.0]],
            dtype=np.complex128,
        ) / math.sqrt(2.0)
    elif gate_kind == "S_DAG":
        value = np.asarray(
            [[1.0, 0.0], [0.0, -1.0j]],
            dtype=np.complex128,
        )
    elif gate_kind == "S":
        value = np.asarray(
            [[1.0, 0.0], [0.0, 1.0j]],
            dtype=np.complex128,
        )
    elif gate_kind == "SWAP":
        value = np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.complex128,
        )
    elif gate_kind == "CX":
        value = np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.complex128,
        )
    else:
        raise ValueError(f"unknown constant gate kind {gate_kind!r}")
    return np.ascontiguousarray(value, dtype=np.complex128)


def _gate_matrix(
    gate_kind: str,
    angle_radians: float | None,
) -> np.ndarray:
    if gate_kind not in _GATE_KINDS:
        raise ValueError(f"unknown native gate kind {gate_kind!r}")
    if gate_kind == "RZ":
        if angle_radians is None:
            raise ValueError("RZ requires angle_radians")
        angle = finite_float64_scalar(
            angle_radians,
            name="RZ angle_radians",
        )
        value = np.asarray(
            [
                [np.exp(-0.5j * angle), 0.0],
                [0.0, np.exp(0.5j * angle)],
            ],
            dtype=np.complex128,
        )
        return np.ascontiguousarray(value, dtype=np.complex128)
    if angle_radians is not None:
        raise ValueError(f"{gate_kind} does not accept angle_radians")
    return _constant_matrix(gate_kind)


def _checked_spectrum(
    values,
    *,
    name: str,
) -> tuple[float, ...]:
    checked = tuple(
        finite_float64_scalar(value, name=f"{name}[{index}]")
        for index, value in enumerate(tuple(values))
    )
    if not checked:
        raise ValueError(f"{name} must be nonempty")
    if any(value < 0.0 for value in checked):
        raise ValueError(f"{name} must be nonnegative")
    for left, right in zip(checked, checked[1:]):
        if right > left + NUMERICAL_TOLERANCE * max(1.0, left):
            raise ValueError(f"{name} must be ordered nonincreasingly")
    return checked


def _keep_counts(
    *,
    full_singular_values: tuple[float, ...],
    configured_max_bond: int | None,
    configured_cutoff: float,
) -> tuple[int, int, int]:
    dimension = len(full_singular_values)
    if configured_cutoff == 0.0:
        keep_by_cutoff = dimension
    else:
        threshold = configured_cutoff * full_singular_values[0]
        keep_by_cutoff = max(
            1,
            sum(value > threshold for value in full_singular_values),
        )
    if configured_max_bond is None:
        keep_by_cap = dimension
    else:
        keep_by_cap = min(dimension, configured_max_bond)
    return (
        keep_by_cutoff,
        keep_by_cap,
        min(keep_by_cutoff, keep_by_cap),
    )


def _truncation_cause(
    *,
    full_dimension: int,
    keep_by_cutoff: int,
    keep_by_cap: int,
    actual_keep: int,
) -> str:
    if actual_keep == full_dimension:
        return "none"
    cap_reduces = keep_by_cap < full_dimension
    cutoff_reduces = keep_by_cutoff < full_dimension
    if cap_reduces and cutoff_reduces:
        return "both"
    if cap_reduces:
        return "max_bond"
    if cutoff_reduces:
        return "cutoff"
    raise ValueError("dimension reduction has no configured cause")


@dataclass(frozen=True)
class NativeGateStep:
    """One raw native gate with its logical and physical targets bound."""

    step_index: int
    role: str
    gate_kind: str
    qubits: tuple[int, ...]
    sites: tuple[object, ...]
    angle_radians: float | None
    matrix_sha256: str
    is_two_site: bool

    def __post_init__(self) -> None:
        step_index = _require_nonnegative_integer(
            self.step_index,
            name="step_index",
        )
        role = _require_nonempty_string(self.role, name="role")
        gate_kind = _require_nonempty_string(
            self.gate_kind,
            name="gate_kind",
        )
        if gate_kind not in _GATE_KINDS:
            raise ValueError(f"unknown gate_kind {gate_kind!r}")
        qubits = tuple(self.qubits)
        sites = tuple(self.sites)
        expected_arity = 2 if gate_kind in ("SWAP", "CX") else 1
        if len(qubits) != expected_arity or len(sites) != expected_arity:
            raise ValueError("gate targets disagree with gate arity")
        checked_qubits = tuple(
            _require_nonnegative_integer(
                qubit,
                name=f"qubits[{index}]",
            )
            for index, qubit in enumerate(qubits)
        )
        if len(set(checked_qubits)) != len(checked_qubits):
            raise ValueError("gate qubits must be distinct")
        checked_sites = tuple(
            _require_hashable(site, name=f"sites[{index}]")
            for index, site in enumerate(sites)
        )
        if len(set(checked_sites)) != len(checked_sites):
            raise ValueError("gate sites must be distinct")
        if gate_kind == "RZ":
            angle = finite_float64_scalar(
                self.angle_radians,
                name="angle_radians",
            )
        else:
            if self.angle_radians is not None:
                raise ValueError(
                    f"{gate_kind} step angle_radians must be None"
                )
            angle = None
        is_two_site = _require_bool(
            self.is_two_site,
            name="is_two_site",
        )
        if is_two_site != (expected_arity == 2):
            raise ValueError("is_two_site disagrees with gate arity")
        matrix_sha256 = _require_sha256(
            self.matrix_sha256,
            name="matrix_sha256",
        )
        expected_sha256 = _matrix_sha256(_gate_matrix(gate_kind, angle))
        if matrix_sha256 != expected_sha256:
            raise ValueError("matrix_sha256 disagrees with the raw gate")
        object.__setattr__(self, "step_index", step_index)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "gate_kind", gate_kind)
        object.__setattr__(self, "qubits", checked_qubits)
        object.__setattr__(self, "sites", checked_sites)
        object.__setattr__(self, "angle_radians", angle)
        object.__setattr__(self, "matrix_sha256", matrix_sha256)
        object.__setattr__(self, "is_two_site", is_two_site)


def _normalize_graph_edges(
    *,
    site_order: tuple[object, ...],
    graph_edges,
) -> tuple[tuple[object, object], ...]:
    site_rank = {site: index for index, site in enumerate(site_order)}
    normalized = []
    seen = set()
    for index, raw_edge in enumerate(tuple(graph_edges)):
        left, right = _require_edge(
            raw_edge,
            name=f"graph_edges[{index}]",
        )
        if left not in site_rank or right not in site_rank:
            raise ValueError("graph edge endpoint is not in site_order")
        key = frozenset((left, right))
        if key in seen:
            raise ValueError("graph_edges contain a duplicate edge")
        seen.add(key)
        if site_rank[left] < site_rank[right]:
            normalized.append((left, right))
        else:
            normalized.append((right, left))
    normalized.sort(key=lambda edge: (site_rank[edge[0]], site_rank[edge[1]]))
    return tuple(normalized)


def _canonical_plan_transcript(
    *,
    compiler_revision: str,
    pauli_word: QubitPauliWord,
    pauli_phase: complex,
    site_order: tuple[object, ...],
    graph_edges: tuple[tuple[object, object], ...],
    angle_radians: float,
    signed_angle_radians: float,
    support: tuple[int, ...],
    support_sites: tuple[object, ...],
    routing_root,
    routing_vertices: tuple[object, ...],
    routing_tree_edges: tuple[tuple[object, object], ...],
    steps: tuple[NativeGateStep, ...],
    precision_dtype: str,
) -> str:
    site_rank = {site: index for index, site in enumerate(site_order)}

    def encoded_edge(edge):
        return [site_rank[edge[0]], site_rank[edge[1]]]

    payload = {
        "schema": "quimb.experimental.gcapeps.native_plan.v1",
        "compiler_revision": compiler_revision,
        "pauli_codes": list(pauli_word.codes),
        "pauli_phase": [pauli_phase.real.hex(), pauli_phase.imag.hex()],
        "site_count": len(site_order),
        "graph_edges": [encoded_edge(edge) for edge in graph_edges],
        "angle_radians": angle_radians.hex(),
        "signed_angle_radians": signed_angle_radians.hex(),
        "support": list(support),
        "support_sites": [site_rank[site] for site in support_sites],
        "routing_root": site_rank[routing_root],
        "routing_vertices": [site_rank[site] for site in routing_vertices],
        "routing_tree_edges": [
            encoded_edge(edge) for edge in routing_tree_edges
        ],
        "steps": [
            {
                "step_index": step.step_index,
                "role": step.role,
                "gate_kind": step.gate_kind,
                "qubits": list(step.qubits),
                "sites": [site_rank[site] for site in step.sites],
                "angle_radians": (
                    None
                    if step.angle_radians is None
                    else step.angle_radians.hex()
                ),
                "matrix_sha256": step.matrix_sha256,
                "is_two_site": step.is_two_site,
            }
            for step in steps
        ],
        "precision_dtype": precision_dtype,
    }
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def _transcript_sha256(transcript: str) -> str:
    checked = _require_nonempty_string(
        transcript,
        name="canonical_transcript",
    )
    return hashlib.sha256(checked.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class NativePauliRotationPlan:
    """A deterministic native compilation of one signed-Pauli rotation."""

    compiler_revision: str
    pauli_word: QubitPauliWord
    pauli_phase: complex
    site_order: tuple[object, ...]
    graph_edges: tuple[tuple[object, object], ...]
    angle_radians: float
    signed_angle_radians: float
    support: tuple[int, ...]
    support_sites: tuple[object, ...]
    routing_root: object
    routing_vertices: tuple[object, ...]
    routing_tree_edges: tuple[tuple[object, object], ...]
    steps: tuple[NativeGateStep, ...]
    canonical_transcript: str
    plan_digest_sha256: str
    precision_dtype: str = "complex128"

    def __post_init__(self) -> None:
        compiler_revision = _require_nonempty_string(
            self.compiler_revision,
            name="compiler_revision",
        )
        if compiler_revision != _COMPILER_REVISION:
            raise ValueError("unknown native compiler revision")
        if not isinstance(self.pauli_word, QubitPauliWord):
            raise TypeError("pauli_word must be a QubitPauliWord")
        if not self.pauli_word.is_hermitian:
            raise ValueError("pauli_word must be Hermitian")
        if self.pauli_word.weight < 2:
            raise ValueError(
                "native Pauli rotation support must have weight at least 2"
            )
        if self.pauli_phase != self.pauli_word.phase:
            raise ValueError("pauli_phase disagrees with pauli_word")
        site_order = tuple(
            _require_hashable(site, name="site_order entry")
            for site in tuple(self.site_order)
        )
        if len(site_order) != self.pauli_word.num_qubits:
            raise ValueError("site_order width disagrees with pauli_word")
        if len(set(site_order)) != len(site_order):
            raise ValueError("site_order must contain unique sites")
        raw_graph_edges = tuple(
            _require_edge(edge, name="graph edge")
            for edge in tuple(self.graph_edges)
        )
        graph_edges = _normalize_graph_edges(
            site_order=site_order,
            graph_edges=raw_graph_edges,
        )
        if raw_graph_edges != graph_edges:
            raise ValueError("graph_edges are not canonically normalized")
        angle = finite_float64_scalar(
            self.angle_radians,
            name="angle_radians",
        )
        signed_angle = finite_float64_scalar(
            self.signed_angle_radians,
            name="signed_angle_radians",
        )
        expected_signed_angle = angle * self.pauli_word.phase.real
        if signed_angle != expected_signed_angle:
            raise ValueError("signed_angle_radians disagrees with Pauli phase")
        support = tuple(
            _require_nonnegative_integer(value, name="support qubit")
            for value in tuple(self.support)
        )
        if support != self.pauli_word.support:
            raise ValueError("support disagrees with pauli_word")
        support_sites = tuple(
            _require_hashable(site, name="support site")
            for site in tuple(self.support_sites)
        )
        expected_support_sites = tuple(site_order[qubit] for qubit in support)
        if support_sites != expected_support_sites:
            raise ValueError("support_sites disagree with site_order")
        routing_root = _require_hashable(
            self.routing_root,
            name="routing_root",
        )
        if routing_root != support_sites[-1]:
            raise ValueError("routing_root must be the last support site")
        routing_vertices = tuple(
            _require_hashable(site, name="routing vertex")
            for site in tuple(self.routing_vertices)
        )
        routing_tree_edges = tuple(
            _require_edge(edge, name="routing_tree_edge")
            for edge in tuple(self.routing_tree_edges)
        )
        expected_tree = deterministic_routing_tree(
            sites=site_order,
            graph_edges=graph_edges,
            terminals=support_sites,
        )
        if routing_vertices != expected_tree.vertices:
            raise ValueError(
                "routing_vertices disagree with deterministic route"
            )
        if routing_tree_edges != expected_tree.edges:
            raise ValueError(
                "routing_tree_edges disagree with deterministic route"
            )
        steps = tuple(self.steps)
        if not steps:
            raise ValueError("native plan must contain at least one step")
        if any(not isinstance(step, NativeGateStep) for step in steps):
            raise TypeError("steps must contain NativeGateStep values")
        if tuple(step.step_index for step in steps) != tuple(
            range(len(steps))
        ):
            raise ValueError("step indices must be contiguous from zero")
        route_edge_keys = {frozenset(edge) for edge in routing_tree_edges}
        for step in steps:
            expected_sites = tuple(site_order[qubit] for qubit in step.qubits)
            if step.sites != expected_sites:
                raise ValueError("step sites disagree with site_order")
            if step.is_two_site and (
                frozenset(step.sites) not in route_edge_keys
            ):
                raise ValueError("two-site step is not a routing-tree edge")
        if self.precision_dtype != "complex128":
            raise ValueError("precision_dtype must be complex128")
        transcript = _require_nonempty_string(
            self.canonical_transcript,
            name="canonical_transcript",
        )
        expected_transcript = _canonical_plan_transcript(
            compiler_revision=compiler_revision,
            pauli_word=self.pauli_word,
            pauli_phase=self.pauli_phase,
            site_order=site_order,
            graph_edges=graph_edges,
            angle_radians=angle,
            signed_angle_radians=signed_angle,
            support=support,
            support_sites=support_sites,
            routing_root=routing_root,
            routing_vertices=routing_vertices,
            routing_tree_edges=routing_tree_edges,
            steps=steps,
            precision_dtype=self.precision_dtype,
        )
        if transcript != expected_transcript:
            raise ValueError("canonical_transcript is inconsistent")
        digest = _require_sha256(
            self.plan_digest_sha256,
            name="plan_digest_sha256",
        )
        if digest != _transcript_sha256(transcript):
            raise ValueError("plan_digest_sha256 is inconsistent")
        object.__setattr__(self, "compiler_revision", compiler_revision)
        object.__setattr__(self, "site_order", site_order)
        object.__setattr__(self, "graph_edges", graph_edges)
        object.__setattr__(self, "angle_radians", angle)
        object.__setattr__(self, "signed_angle_radians", signed_angle)
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "support_sites", support_sites)
        object.__setattr__(self, "routing_root", routing_root)
        object.__setattr__(self, "routing_vertices", routing_vertices)
        object.__setattr__(
            self,
            "routing_tree_edges",
            routing_tree_edges,
        )
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "canonical_transcript", transcript)
        object.__setattr__(self, "plan_digest_sha256", digest)


@dataclass(frozen=True)
class NativeSplitRecord:
    """Cause-checked local spectrum for one native two-site split."""

    step_index: int
    gate_role: str
    edge: tuple[object, object]
    ordered_sites: tuple[object, object]
    configured_max_bond: int | None
    configured_cutoff: float
    configured_cutoff_mode: str
    full_singular_values: tuple[float, ...]
    kept_singular_values: tuple[float, ...]
    full_bond_dimension: int
    kept_bond_dimension: int
    pre_split_weight: float
    discarded_squared_weight: float
    discarded_fraction: float
    keep_by_cutoff: int
    keep_by_cap: int
    actual_keep: int
    cause: str
    dimension_reduced: bool
    positive_discarded_weight: bool
    positive_discarded_weight_threshold: float
    not_a_global_error_bound: bool = True

    def __post_init__(self) -> None:
        step_index = _require_nonnegative_integer(
            self.step_index,
            name="step_index",
        )
        gate_role = _require_nonempty_string(
            self.gate_role,
            name="gate_role",
        )
        edge = _require_edge(self.edge, name="edge")
        ordered_sites = _require_edge(
            self.ordered_sites,
            name="ordered_sites",
        )
        if frozenset(edge) != frozenset(ordered_sites):
            raise ValueError("edge and ordered_sites disagree")
        max_bond = _require_positive_integer_or_none(
            self.configured_max_bond,
            name="configured_max_bond",
        )
        cutoff = finite_float64_scalar(
            self.configured_cutoff,
            name="configured_cutoff",
        )
        if cutoff < 0.0:
            raise ValueError("configured_cutoff must be nonnegative")
        cutoff_mode = _require_nonempty_string(
            self.configured_cutoff_mode,
            name="configured_cutoff_mode",
        )
        if cutoff_mode != "rel":
            raise ValueError("configured_cutoff_mode must be 'rel'")
        full = _checked_spectrum(
            self.full_singular_values,
            name="full_singular_values",
        )
        kept = _checked_spectrum(
            self.kept_singular_values,
            name="kept_singular_values",
        )
        full_dimension = _require_positive_integer_or_none(
            self.full_bond_dimension,
            name="full_bond_dimension",
        )
        kept_dimension = _require_positive_integer_or_none(
            self.kept_bond_dimension,
            name="kept_bond_dimension",
        )
        if full_dimension != len(full):
            raise ValueError("full_bond_dimension disagrees with spectrum")
        if kept_dimension != len(kept):
            raise ValueError("kept_bond_dimension disagrees with spectrum")
        expected_cutoff, expected_cap, expected_keep = _keep_counts(
            full_singular_values=full,
            configured_max_bond=max_bond,
            configured_cutoff=cutoff,
        )
        keep_by_cutoff = _require_positive_integer_or_none(
            self.keep_by_cutoff,
            name="keep_by_cutoff",
        )
        keep_by_cap = _require_positive_integer_or_none(
            self.keep_by_cap,
            name="keep_by_cap",
        )
        actual_keep = _require_positive_integer_or_none(
            self.actual_keep,
            name="actual_keep",
        )
        if keep_by_cutoff != expected_cutoff:
            raise ValueError("keep_by_cutoff is inconsistent")
        if keep_by_cap != expected_cap:
            raise ValueError("keep_by_cap is inconsistent")
        if actual_keep != expected_keep:
            raise ValueError("actual_keep is inconsistent")
        if kept_dimension != actual_keep:
            raise ValueError("kept_bond_dimension disagrees with actual_keep")
        if not np.allclose(
            np.asarray(kept, dtype=np.float64),
            np.asarray(full[:actual_keep], dtype=np.float64),
            rtol=NUMERICAL_TOLERANCE,
            atol=NUMERICAL_TOLERANCE,
        ):
            raise ValueError("kept spectrum is not the full-spectrum prefix")
        expected_weight = float(
            np.sum(np.square(np.asarray(full, dtype=np.float64)))
        )
        if not math.isfinite(expected_weight) or expected_weight <= 0.0:
            raise ValueError("pre-split spectrum has nonpositive weight")
        expected_discarded = float(
            np.sum(np.square(np.asarray(full[actual_keep:], dtype=np.float64)))
        )
        expected_fraction = expected_discarded / expected_weight
        pre_split_weight = finite_float64_scalar(
            self.pre_split_weight,
            name="pre_split_weight",
        )
        discarded_weight = finite_float64_scalar(
            self.discarded_squared_weight,
            name="discarded_squared_weight",
        )
        discarded_fraction = finite_float64_scalar(
            self.discarded_fraction,
            name="discarded_fraction",
        )
        if not _float_matches(pre_split_weight, expected_weight):
            raise ValueError("pre_split_weight is inconsistent")
        if not _float_matches(discarded_weight, expected_discarded):
            raise ValueError("discarded_squared_weight is inconsistent")
        if not _float_matches(discarded_fraction, expected_fraction):
            raise ValueError("discarded_fraction is inconsistent")
        cause = _require_nonempty_string(self.cause, name="cause")
        if cause not in _CAUSES:
            raise ValueError(f"unknown truncation cause {cause!r}")
        expected_cause = _truncation_cause(
            full_dimension=full_dimension,
            keep_by_cutoff=keep_by_cutoff,
            keep_by_cap=keep_by_cap,
            actual_keep=actual_keep,
        )
        if cause != expected_cause:
            raise ValueError("cause is inconsistent")
        dimension_reduced = _require_bool(
            self.dimension_reduced,
            name="dimension_reduced",
        )
        if dimension_reduced != (actual_keep < full_dimension):
            raise ValueError("dimension_reduced is inconsistent")
        positive_threshold = finite_float64_scalar(
            self.positive_discarded_weight_threshold,
            name="positive_discarded_weight_threshold",
        )
        if positive_threshold != NUMERICAL_TOLERANCE:
            raise ValueError(
                "positive_discarded_weight_threshold is not shared tolerance"
            )
        positive_discarded = _require_bool(
            self.positive_discarded_weight,
            name="positive_discarded_weight",
        )
        if positive_discarded != (expected_discarded > positive_threshold):
            raise ValueError("positive_discarded_weight is inconsistent")
        not_global = _require_bool(
            self.not_a_global_error_bound,
            name="not_a_global_error_bound",
        )
        if not not_global:
            raise ValueError("split record cannot claim a global error bound")
        object.__setattr__(self, "step_index", step_index)
        object.__setattr__(self, "gate_role", gate_role)
        object.__setattr__(self, "edge", edge)
        object.__setattr__(self, "ordered_sites", ordered_sites)
        object.__setattr__(self, "configured_max_bond", max_bond)
        object.__setattr__(self, "configured_cutoff", cutoff)
        object.__setattr__(self, "configured_cutoff_mode", cutoff_mode)
        object.__setattr__(self, "full_singular_values", full)
        object.__setattr__(self, "kept_singular_values", kept)
        object.__setattr__(
            self,
            "full_bond_dimension",
            full_dimension,
        )
        object.__setattr__(
            self,
            "kept_bond_dimension",
            kept_dimension,
        )
        object.__setattr__(self, "pre_split_weight", pre_split_weight)
        object.__setattr__(
            self,
            "discarded_squared_weight",
            discarded_weight,
        )
        object.__setattr__(
            self,
            "discarded_fraction",
            discarded_fraction,
        )
        object.__setattr__(self, "keep_by_cutoff", keep_by_cutoff)
        object.__setattr__(self, "keep_by_cap", keep_by_cap)
        object.__setattr__(self, "actual_keep", actual_keep)
        object.__setattr__(self, "cause", cause)
        object.__setattr__(
            self,
            "dimension_reduced",
            dimension_reduced,
        )
        object.__setattr__(
            self,
            "positive_discarded_weight",
            positive_discarded,
        )
        object.__setattr__(
            self,
            "positive_discarded_weight_threshold",
            positive_threshold,
        )
        object.__setattr__(
            self,
            "not_a_global_error_bound",
            not_global,
        )


@dataclass(frozen=True)
class NativeTruncationLedger:
    """Aggregate of local split diagnostics for one native plan."""

    compiler_revision: str
    plan_digest_sha256: str
    plan_step_count: int
    two_site_step_count: int
    split_records: tuple[NativeSplitRecord, ...]
    positive_discarded_event_count: int
    dimension_reduction_event_count: int
    total_discarded_squared_weight_diagnostic_only: float
    any_smudging_applied: bool
    not_a_global_error_bound: bool = True

    def __post_init__(self) -> None:
        compiler_revision = _require_nonempty_string(
            self.compiler_revision,
            name="compiler_revision",
        )
        if compiler_revision != _COMPILER_REVISION:
            raise ValueError("unknown native compiler revision")
        plan_digest = _require_sha256(
            self.plan_digest_sha256,
            name="plan_digest_sha256",
        )
        plan_step_count = _require_nonnegative_integer(
            self.plan_step_count,
            name="plan_step_count",
        )
        two_site_count = _require_nonnegative_integer(
            self.two_site_step_count,
            name="two_site_step_count",
        )
        records = tuple(self.split_records)
        if any(not isinstance(row, NativeSplitRecord) for row in records):
            raise TypeError(
                "split_records must contain NativeSplitRecord values"
            )
        if len(records) != two_site_count:
            raise ValueError(
                "two_site_step_count disagrees with split_records"
            )
        record_indices = tuple(row.step_index for row in records)
        if record_indices != tuple(sorted(record_indices)):
            raise ValueError("split records must be step ordered")
        if len(set(record_indices)) != len(record_indices):
            raise ValueError("split records contain a duplicate step")
        if any(index >= plan_step_count for index in record_indices):
            raise ValueError("split record lies outside the plan")
        expected_positive = sum(
            row.positive_discarded_weight for row in records
        )
        expected_reductions = sum(row.dimension_reduced for row in records)
        positive_count = _require_nonnegative_integer(
            self.positive_discarded_event_count,
            name="positive_discarded_event_count",
        )
        reduction_count = _require_nonnegative_integer(
            self.dimension_reduction_event_count,
            name="dimension_reduction_event_count",
        )
        if positive_count != expected_positive:
            raise ValueError("positive_discarded_event_count is inconsistent")
        if reduction_count != expected_reductions:
            raise ValueError("dimension_reduction_event_count is inconsistent")
        expected_total = math.fsum(
            row.discarded_squared_weight for row in records
        )
        total = finite_float64_scalar(
            self.total_discarded_squared_weight_diagnostic_only,
            name="total_discarded_squared_weight_diagnostic_only",
        )
        if not _float_matches(total, expected_total):
            raise ValueError("total discarded squared weight is inconsistent")
        smudging = _require_bool(
            self.any_smudging_applied,
            name="any_smudging_applied",
        )
        not_global = _require_bool(
            self.not_a_global_error_bound,
            name="not_a_global_error_bound",
        )
        if not not_global:
            raise ValueError("ledger cannot claim a global error bound")
        object.__setattr__(self, "compiler_revision", compiler_revision)
        object.__setattr__(self, "plan_digest_sha256", plan_digest)
        object.__setattr__(self, "plan_step_count", plan_step_count)
        object.__setattr__(self, "two_site_step_count", two_site_count)
        object.__setattr__(self, "split_records", records)
        object.__setattr__(
            self,
            "positive_discarded_event_count",
            positive_count,
        )
        object.__setattr__(
            self,
            "dimension_reduction_event_count",
            reduction_count,
        )
        object.__setattr__(
            self,
            "total_discarded_squared_weight_diagnostic_only",
            total,
        )
        object.__setattr__(self, "any_smudging_applied", smudging)
        object.__setattr__(
            self,
            "not_a_global_error_bound",
            not_global,
        )


@dataclass(frozen=True)
class NativeExecutionResult:
    """An independently owned native candidate and its local ledger."""

    circuit: CircuitPEPSSimpleUpdate
    plan: NativePauliRotationPlan
    ledger: NativeTruncationLedger
    plan_digest_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.circuit, CircuitPEPSSimpleUpdate):
            raise TypeError("circuit must be a CircuitPEPSSimpleUpdate")
        if not isinstance(self.plan, NativePauliRotationPlan):
            raise TypeError("plan must be a NativePauliRotationPlan")
        if not isinstance(self.ledger, NativeTruncationLedger):
            raise TypeError("ledger must be a NativeTruncationLedger")
        if self.ledger.compiler_revision != self.plan.compiler_revision:
            raise ValueError("ledger compiler revision disagrees with plan")
        if self.ledger.plan_step_count != len(self.plan.steps):
            raise ValueError("ledger plan step count disagrees with plan")
        two_site_steps = tuple(
            step for step in self.plan.steps if step.is_two_site
        )
        if self.ledger.two_site_step_count != len(two_site_steps):
            raise ValueError("ledger two-site count disagrees with plan")
        site_rank = {
            site: index for index, site in enumerate(self.plan.site_order)
        }
        for row, step in zip(
            self.ledger.split_records,
            two_site_steps,
        ):
            expected_edge = tuple(
                sorted(step.sites, key=site_rank.__getitem__)
            )
            if row.step_index != step.step_index:
                raise ValueError("split record step disagrees with plan")
            if row.gate_role != step.role:
                raise ValueError("split record role disagrees with plan")
            if row.ordered_sites != step.sites:
                raise ValueError("split ordered sites disagree with plan")
            if row.edge != expected_edge:
                raise ValueError("split edge disagrees with plan")
        digest = _require_sha256(
            self.plan_digest_sha256,
            name="plan_digest_sha256",
        )
        if digest != self.plan.plan_digest_sha256:
            raise ValueError("result digest disagrees with plan")
        if digest != self.ledger.plan_digest_sha256:
            raise ValueError("result digest disagrees with ledger")
        object.__setattr__(self, "plan_digest_sha256", digest)


def _tree_path(
    *,
    start,
    goal,
    vertices,
    edges,
    site_rank,
) -> tuple[object, ...]:
    adjacency = {site: set() for site in vertices}
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    parent = {start: None}
    frontier = [start]
    while frontier:
        current = frontier.pop(0)
        if current == goal:
            break
        for neighbor in sorted(
            adjacency[current],
            key=site_rank.__getitem__,
        ):
            if neighbor not in parent:
                parent[neighbor] = current
                frontier.append(neighbor)
    if goal not in parent:
        raise ValueError("routing tree has no terminal-to-root path")
    reverse_path = [goal]
    while reverse_path[-1] != start:
        reverse_path.append(parent[reverse_path[-1]])
    return tuple(reversed(reverse_path))


def compile_native_pauli_rotation(
    word,
    angle_radians,
    *,
    site_order,
    graph_edges,
) -> NativePauliRotationPlan:
    """Compile one Hermitian Pauli rotation into graph-edge raw gates.

    Router sites are borrowed only through forward and reverse SWAPs. They do
    not acquire a local Pauli factor. Each remote-CX gadget restores all
    borrowed logical states before the next terminal is processed.
    """

    if not isinstance(word, QubitPauliWord):
        raise TypeError("word must be a QubitPauliWord")
    if not word.is_hermitian:
        raise ValueError("word must be Hermitian")
    if word.weight < 2:
        raise ValueError(
            "native Pauli rotation support must have weight at least 2"
        )
    angle = finite_float64_scalar(
        angle_radians,
        name="angle_radians",
    )
    sites = tuple(site_order)
    if len(sites) != word.num_qubits:
        raise ValueError("word width must equal site_order length")
    for index, site in enumerate(sites):
        _require_hashable(site, name=f"site_order[{index}]")
    if len(set(sites)) != len(sites):
        raise ValueError("site_order must contain unique sites")
    edges = _normalize_graph_edges(
        site_order=sites,
        graph_edges=graph_edges,
    )
    site_rank = {site: index for index, site in enumerate(sites)}
    support = word.support
    support_sites = tuple(sites[qubit] for qubit in support)
    tree = deterministic_routing_tree(
        sites=sites,
        graph_edges=edges,
        terminals=support_sites,
    )
    routing_root = support_sites[-1]
    signed_angle = angle * word.phase.real
    steps = []

    def append_step(
        *,
        role: str,
        gate_kind: str,
        step_sites,
        step_angle: float | None = None,
    ) -> None:
        checked_sites = tuple(step_sites)
        matrix = _gate_matrix(gate_kind, step_angle)
        steps.append(
            NativeGateStep(
                step_index=len(steps),
                role=role,
                gate_kind=gate_kind,
                qubits=tuple(site_rank[site] for site in checked_sites),
                sites=checked_sites,
                angle_radians=step_angle,
                matrix_sha256=_matrix_sha256(matrix),
                is_two_site=(len(checked_sites) == 2),
            )
        )

    for qubit, site in zip(support, support_sites):
        code = word.codes[qubit]
        if code == 1:
            append_step(
                role="basis_pre",
                gate_kind="H",
                step_sites=(site,),
            )
        elif code == 2:
            append_step(
                role="basis_pre",
                gate_kind="S_DAG",
                step_sites=(site,),
            )
            append_step(
                role="basis_pre",
                gate_kind="H",
                step_sites=(site,),
            )

    def append_remote_cx(*, terminal, phase: str) -> None:
        path = _tree_path(
            start=terminal,
            goal=routing_root,
            vertices=tree.vertices,
            edges=tree.edges,
            site_rank=site_rank,
        )
        forward_swap_edges = tuple(zip(path[:-2], path[1:-1]))
        for left, right in forward_swap_edges:
            append_step(
                role=f"parity_{phase}_swap_forward",
                gate_kind="SWAP",
                step_sites=(left, right),
            )
        append_step(
            role=f"parity_{phase}_cnot",
            gate_kind="CX",
            step_sites=(path[-2], path[-1]),
        )
        for left, right in reversed(forward_swap_edges):
            append_step(
                role=f"parity_{phase}_swap_restore",
                gate_kind="SWAP",
                step_sites=(left, right),
            )

    nonroot_terminals = tuple(
        site for site in support_sites if site != routing_root
    )
    for terminal in nonroot_terminals:
        append_remote_cx(terminal=terminal, phase="compute")
    append_step(
        role="root_rotation",
        gate_kind="RZ",
        step_sites=(routing_root,),
        step_angle=signed_angle,
    )
    for terminal in reversed(nonroot_terminals):
        append_remote_cx(terminal=terminal, phase="uncompute")

    for qubit, site in reversed(tuple(zip(support, support_sites))):
        code = word.codes[qubit]
        if code == 1:
            append_step(
                role="basis_post",
                gate_kind="H",
                step_sites=(site,),
            )
        elif code == 2:
            append_step(
                role="basis_post",
                gate_kind="H",
                step_sites=(site,),
            )
            append_step(
                role="basis_post",
                gate_kind="S",
                step_sites=(site,),
            )

    frozen_steps = tuple(steps)
    transcript = _canonical_plan_transcript(
        compiler_revision=_COMPILER_REVISION,
        pauli_word=word,
        pauli_phase=word.phase,
        site_order=sites,
        graph_edges=edges,
        angle_radians=angle,
        signed_angle_radians=signed_angle,
        support=support,
        support_sites=support_sites,
        routing_root=routing_root,
        routing_vertices=tree.vertices,
        routing_tree_edges=tree.edges,
        steps=frozen_steps,
        precision_dtype="complex128",
    )
    return NativePauliRotationPlan(
        compiler_revision=_COMPILER_REVISION,
        pauli_word=word,
        pauli_phase=word.phase,
        site_order=sites,
        graph_edges=edges,
        angle_radians=angle,
        signed_angle_radians=signed_angle,
        support=support,
        support_sites=support_sites,
        routing_root=routing_root,
        routing_vertices=tree.vertices,
        routing_tree_edges=tree.edges,
        steps=frozen_steps,
        canonical_transcript=transcript,
        plan_digest_sha256=_transcript_sha256(transcript),
    )


def _independent_circuit_copy(
    circuit: CircuitPEPSSimpleUpdate,
) -> CircuitPEPSSimpleUpdate:
    """Copy every mutable circuit branch surface used by native execution."""

    new = circuit.copy()
    new._psi = circuit._psi.copy(deep=True)
    new.gauges = {
        index: copy.deepcopy(value) for index, value in circuit.gauges.items()
    }
    new.gate_opts = copy.deepcopy(circuit.gate_opts)
    new._backend_gate_cache = {}
    new._storage = {}
    new._sampled_conditionals = {}
    new._sample_n_gates = -1
    new._equilibrate_opts = copy.deepcopy(circuit._equilibrate_opts)
    return new


def _materialize_structural_zero_gauges(
    circuit: CircuitPEPSSimpleUpdate,
) -> None:
    """Absorb exact-zero gauges without using an unstable inverse.

    This is an exact representation change. It is not cutoff, smudging, or
    truncation. A later gate on the same edge emits a fresh split gauge.
    """

    inner_indices = set(circuit._psi.inner_inds())
    for index, gauge in tuple(circuit.gauges.items()):
        if not np.any(gauge == 0.0):
            continue
        if index not in inner_indices:
            raise ValueError("structural-zero gauge is not an inner bond")
        circuit._psi.gauge_simple_insert(
            {index: gauge},
            remove=False,
            smudge=0.0,
            power=1.0,
        )
        del circuit.gauges[index]
    validate_numpy_complex128_peps(
        psi=circuit._psi,
        gauges=circuit.gauges,
    )


def _validate_native_circuit(circuit: CircuitPEPSSimpleUpdate) -> dict:
    validate_numpy_complex128_peps(
        psi=circuit._psi,
        gauges=circuit.gauges,
    )
    for index, gauge in circuit.gauges.items():
        if not isinstance(gauge, np.ndarray):
            raise TypeError(f"gauge {index!r} must be a NumPy array")
        if gauge.dtype != _FLOAT64:
            raise TypeError(
                f"gauge {index!r} dtype must be float64, got {gauge.dtype}"
            )
        if gauge.ndim != 1:
            raise ValueError(f"gauge {index!r} must be one-dimensional")
    options = circuit.gate_opts
    max_bond = _require_positive_integer_or_none(
        options.get("max_bond"),
        name="gate_opts['max_bond']",
    )
    cutoff = finite_float64_scalar(
        options.get("cutoff", 0.0),
        name="gate_opts['cutoff']",
    )
    if cutoff < 0.0:
        raise ValueError("gate_opts['cutoff'] must be nonnegative")
    cutoff_mode = options.get("cutoff_mode")
    if cutoff_mode != "rel":
        raise ValueError("gate_opts['cutoff_mode'] must be 'rel'")
    if options.get("renorm") is not False:
        raise ValueError("gate_opts['renorm'] must be exactly False")
    smudge = finite_float64_scalar(
        options.get("smudge", 0.0),
        name="gate_opts['smudge']",
    )
    if smudge < 0.0:
        raise ValueError("gate_opts['smudge'] must be nonnegative")
    if options.get("method") != "svd":
        raise ValueError("gate_opts['method'] must be 'svd'")
    if options.get("absorb") not in (None,):
        raise ValueError("gate_opts['absorb'] must be None or absent")
    if "info" in options:
        raise ValueError("gate_opts cannot contain a persistent info mapping")
    if circuit._equilibrate_every is not None:
        raise ValueError("native evidence requires equilibrate_every=None")
    return {
        "max_bond": max_bond,
        "cutoff": cutoff,
        "cutoff_mode": cutoff_mode,
        "smudge": smudge,
    }


def _validate_plan_for_circuit(
    *,
    circuit: CircuitPEPSSimpleUpdate,
    plan: NativePauliRotationPlan,
) -> None:
    circuit_sites = tuple(circuit.sites)
    if len(plan.site_order) != len(circuit_sites):
        raise ValueError("plan site_order width disagrees with circuit")
    if set(plan.site_order) != set(circuit_sites):
        raise ValueError("plan site_order does not match circuit sites")
    circuit_edges = _normalize_graph_edges(
        site_order=plan.site_order,
        graph_edges=circuit.edges,
    )
    if circuit_edges != plan.graph_edges:
        raise ValueError("plan graph_edges do not match circuit geometry")
    expected_plan = compile_native_pauli_rotation(
        plan.pauli_word,
        plan.angle_radians,
        site_order=plan.site_order,
        graph_edges=plan.graph_edges,
    )
    if plan != expected_plan:
        raise ValueError(
            "native plan differs from canonical compiler transcript"
        )


def _numpy_float64_spectrum(
    gauge,
    *,
    name: str,
) -> tuple[float, ...]:
    if not isinstance(gauge, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if gauge.dtype != _FLOAT64:
        raise TypeError(f"{name} dtype must be float64, got {gauge.dtype}")
    if gauge.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not gauge.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if not np.isfinite(gauge).all():
        raise ValueError(f"{name} contains a non-finite value")
    return _checked_spectrum(tuple(float(value) for value in gauge), name=name)


def _split_record(
    *,
    step: NativeGateStep,
    full_singular_values: tuple[float, ...],
    kept_singular_values: tuple[float, ...],
    configured_max_bond: int | None,
    configured_cutoff: float,
    configured_cutoff_mode: str,
) -> NativeSplitRecord:
    keep_by_cutoff, keep_by_cap, actual_keep = _keep_counts(
        full_singular_values=full_singular_values,
        configured_max_bond=configured_max_bond,
        configured_cutoff=configured_cutoff,
    )
    if len(kept_singular_values) != actual_keep:
        raise ValueError(
            "candidate kept dimension disagrees with configured truncation"
        )
    if not np.allclose(
        np.asarray(kept_singular_values, dtype=np.float64),
        np.asarray(
            full_singular_values[:actual_keep],
            dtype=np.float64,
        ),
        rtol=NUMERICAL_TOLERANCE,
        atol=NUMERICAL_TOLERANCE,
    ):
        raise ValueError("candidate kept spectrum is not the uncapped prefix")
    full_array = np.asarray(full_singular_values, dtype=np.float64)
    pre_weight = float(np.sum(np.square(full_array)))
    discarded_weight = float(np.sum(np.square(full_array[actual_keep:])))
    if not math.isfinite(pre_weight) or pre_weight <= 0.0:
        raise ValueError("uncapped shadow has nonpositive split weight")
    discarded_fraction = discarded_weight / pre_weight
    rank = {site: qubit for qubit, site in zip(step.qubits, step.sites)}
    edge = tuple(sorted(step.sites, key=rank.__getitem__))
    return NativeSplitRecord(
        step_index=step.step_index,
        gate_role=step.role,
        edge=edge,
        ordered_sites=step.sites,
        configured_max_bond=configured_max_bond,
        configured_cutoff=configured_cutoff,
        configured_cutoff_mode=configured_cutoff_mode,
        full_singular_values=full_singular_values,
        kept_singular_values=kept_singular_values,
        full_bond_dimension=len(full_singular_values),
        kept_bond_dimension=len(kept_singular_values),
        pre_split_weight=pre_weight,
        discarded_squared_weight=discarded_weight,
        discarded_fraction=discarded_fraction,
        keep_by_cutoff=keep_by_cutoff,
        keep_by_cap=keep_by_cap,
        actual_keep=actual_keep,
        cause=_truncation_cause(
            full_dimension=len(full_singular_values),
            keep_by_cutoff=keep_by_cutoff,
            keep_by_cap=keep_by_cap,
            actual_keep=actual_keep,
        ),
        dimension_reduced=(actual_keep < len(full_singular_values)),
        positive_discarded_weight=(discarded_weight > NUMERICAL_TOLERANCE),
        positive_discarded_weight_threshold=NUMERICAL_TOLERANCE,
    )


def execute_native_pauli_rotation(
    circuit,
    plan,
) -> NativeExecutionResult:
    """Execute a native plan on an independent circuit candidate.

    The caller-owned circuit is never mutated. For each two-site gate, an
    independent uncapped shadow starts from the same candidate pre-state. The
    shadow records only the full local split spectrum and is then discarded.
    """

    if not isinstance(circuit, CircuitPEPSSimpleUpdate):
        raise TypeError("circuit must be a CircuitPEPSSimpleUpdate")
    candidate = _independent_circuit_copy(circuit)
    if not isinstance(plan, NativePauliRotationPlan):
        raise TypeError("plan must be a NativePauliRotationPlan")
    options = _validate_native_circuit(candidate)
    _validate_plan_for_circuit(circuit=candidate, plan=plan)
    initial_gate_count = len(candidate._gates)
    split_records = []
    for step in plan.steps:
        _materialize_structural_zero_gauges(candidate)
        matrix = _gate_matrix(step.gate_kind, step.angle_radians)
        if _matrix_sha256(matrix) != step.matrix_sha256:
            raise ValueError(
                "native gate matrix hash changed before execution"
            )
        gate = Gate.from_raw(matrix, qubits=step.sites)
        if not step.is_two_site:
            candidate.apply_gates((gate,))
            _validate_native_circuit(candidate)
            continue
        shadow = _independent_circuit_copy(candidate)
        shadow_gate = Gate.from_raw(matrix.copy(), qubits=step.sites)
        shadow.apply_gates(
            (shadow_gate,),
            max_bond=None,
            cutoff=0.0,
            cutoff_mode="rel",
            renorm=False,
        )
        candidate.apply_gates((gate,))
        _validate_native_circuit(shadow)
        _validate_native_circuit(candidate)
        shadow_bond = shadow._psi.bond(*step.sites)
        candidate_bond = candidate._psi.bond(*step.sites)
        if shadow_bond not in shadow.gauges:
            raise ValueError("uncapped shadow did not emit its bond gauge")
        if candidate_bond not in candidate.gauges:
            raise ValueError("candidate did not emit its bond gauge")
        full_spectrum = _numpy_float64_spectrum(
            shadow.gauges[shadow_bond],
            name=f"uncapped shadow spectrum at step {step.step_index}",
        )
        kept_spectrum = _numpy_float64_spectrum(
            candidate.gauges[candidate_bond],
            name=f"candidate kept spectrum at step {step.step_index}",
        )
        split_records.append(
            _split_record(
                step=step,
                full_singular_values=full_spectrum,
                kept_singular_values=kept_spectrum,
                configured_max_bond=options["max_bond"],
                configured_cutoff=options["cutoff"],
                configured_cutoff_mode=options["cutoff_mode"],
            )
        )
    if len(candidate._gates) != initial_gate_count + len(plan.steps):
        raise ValueError("candidate gate count disagrees with native plan")
    validate_numpy_complex128_peps(
        psi=candidate._psi,
        gauges=candidate.gauges,
    )
    records = tuple(split_records)
    ledger = NativeTruncationLedger(
        compiler_revision=plan.compiler_revision,
        plan_digest_sha256=plan.plan_digest_sha256,
        plan_step_count=len(plan.steps),
        two_site_step_count=sum(step.is_two_site for step in plan.steps),
        split_records=records,
        positive_discarded_event_count=sum(
            row.positive_discarded_weight for row in records
        ),
        dimension_reduction_event_count=sum(
            row.dimension_reduced for row in records
        ),
        total_discarded_squared_weight_diagnostic_only=math.fsum(
            row.discarded_squared_weight for row in records
        ),
        any_smudging_applied=(options["smudge"] > 0.0),
    )
    return NativeExecutionResult(
        circuit=candidate,
        plan=plan,
        ledger=ledger,
        plan_digest_sha256=plan.plan_digest_sha256,
    )
