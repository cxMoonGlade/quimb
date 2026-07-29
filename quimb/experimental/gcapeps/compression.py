"""Raw Quimb identity compression for exact tree-routed PEPO updates.

This module is intentionally separate from both the exact PEPO construction
ledger and the native physical-gate compiler.  It accepts an already validated
exact construction, follows that construction ledger's routed-edge order, and
re-splits each routed bond with an identity operator through the private
``_psi.gate_simple_`` seam.  No physical gate is appended.

An optional uncapped shadow records local singular-value tails.  Those tails
are simple-update diagnostics only; they are not whole-state error bounds.
"""

from __future__ import annotations

import copy
import hashlib
import math
import numbers
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from ...tensor.circuit.peps import CircuitPEPSSimpleUpdate
from ._numerics import NUMERICAL_TOLERANCE, finite_float64_scalar
from .ownership import (
    _emit_ownership_event,
    _require_optional_ownership_callback,
)
from .pepo import EdgeBondUpdate, validate_numpy_complex128_peps

_COMPRESSION_REVISION = "gcapeps_tree_identity_compression.v1"
_COMPLEX128 = np.dtype(np.complex128)
_FLOAT64 = np.dtype(np.float64)
_IDENTITY_2Q = np.ascontiguousarray(
    np.eye(4, dtype=np.complex128),
    dtype=np.complex128,
)
_IDENTITY_2Q_SHA256 = hashlib.sha256(
    _IDENTITY_2Q.tobytes(order="C")
).hexdigest()
_POSITIVE_TAIL_THRESHOLD = 1e-12
_ALLOWED_HIGH_LEVEL_OPTIONS = frozenset(
    (
        "max_bond",
        "cutoff",
        "cutoff_mode",
        "method",
        "renorm",
        "absorb",
        "smudge",
        "power",
    )
)
_STRIPPED_HIGH_LEVEL_OPTIONS = frozenset(("contract", "propagate_tags"))
_NO_SHADOW_CAUSE = "not_observed_without_shadow"


def _null_stage_span(_stage_name):
    """Return a no-op timing span."""

    return nullcontext()


def _coerce_stage_span_factory(span_factory):
    """Validate the optional per-split timing seam."""

    if span_factory is None:
        return _null_stage_span
    if not callable(span_factory):
        raise TypeError("span_factory must be callable or None")
    return span_factory


def _require_nonnegative_integer(value, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    checked = int(value)
    if checked < 0:
        raise ValueError(f"{name} must be nonnegative")
    return checked


def _require_positive_integer(value, *, name: str) -> int:
    checked = _require_nonnegative_integer(value, name=name)
    if checked == 0:
        raise ValueError(f"{name} must be positive")
    return checked


def _require_positive_integer_or_none(value, *, name: str) -> int | None:
    if value is None:
        return None
    return _require_positive_integer(value, name=name)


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


def _require_edge(value, *, name: str) -> tuple[object, object]:
    edge = tuple(value)
    if len(edge) != 2:
        raise ValueError(f"{name} must contain two endpoints")
    left = _require_hashable(edge[0], name=f"{name}[0]")
    right = _require_hashable(edge[1], name=f"{name}[1]")
    if left == right:
        raise ValueError(f"{name} cannot be a self-edge")
    return (left, right)


def _require_sha256(value, *, name: str) -> str:
    checked = _require_nonempty_string(value, name=name)
    if len(checked) != 64 or checked != checked.lower():
        raise ValueError(f"{name} must be 64 lowercase hexadecimal characters")
    try:
        bytes.fromhex(checked)
    except ValueError as exc:
        raise ValueError(f"{name} must be hexadecimal") from exc
    return checked


def _float_matches(observed: float, expected: float) -> bool:
    return abs(observed - expected) <= NUMERICAL_TOLERANCE * max(
        1.0,
        abs(expected),
    )


def _checked_spectrum(values, *, name: str) -> tuple[float, ...]:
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
            raise ValueError(f"{name} must be nonincreasing")
    return checked


def _independent_circuit_copy(
    circuit: CircuitPEPSSimpleUpdate,
) -> CircuitPEPSSimpleUpdate:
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


def _update_hash_part(hasher, value: bytes) -> None:
    hasher.update(len(value).to_bytes(8, byteorder="big", signed=False))
    hasher.update(value)


def _raw_state_sha256(circuit: CircuitPEPSSimpleUpdate) -> str:
    """Bind private arrays, indices, and gauges without ``circuit.psi``."""

    validate_numpy_complex128_peps(
        psi=circuit._psi,
        gauges=circuit.gauges,
    )
    hasher = hashlib.sha256()
    _update_hash_part(hasher, b"gcapeps-raw-circuit-state-v1")
    for site in circuit.sites:
        tensors = circuit._psi.select_tensors(
            circuit._psi.site_tag(site),
            which="all",
        )
        if len(tensors) != 1:
            raise ValueError("raw carrier must contain one tensor per site")
        tensor = tensors[0]
        array = np.asarray(tensor.data)
        if array.dtype != _COMPLEX128:
            raise TypeError("raw carrier tensor dtype must be complex128")
        if not np.isfinite(array).all():
            raise ValueError("raw carrier tensor contains a non-finite value")
        _update_hash_part(hasher, repr(site).encode("utf-8"))
        _update_hash_part(hasher, repr(tuple(tensor.inds)).encode("utf-8"))
        _update_hash_part(hasher, repr(tuple(array.shape)).encode("ascii"))
        _update_hash_part(
            hasher,
            np.ascontiguousarray(
                array,
                dtype=np.complex128,
            ).tobytes(order="C"),
        )
    for index in sorted(circuit.gauges):
        gauge = circuit.gauges[index]
        _update_hash_part(hasher, index.encode("utf-8"))
        _update_hash_part(hasher, repr(tuple(gauge.shape)).encode("ascii"))
        _update_hash_part(hasher, gauge.tobytes(order="C"))
    return hasher.hexdigest()


def _validate_float64_gauge(gauge, *, name: str) -> np.ndarray:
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
    if np.any(gauge < 0.0):
        raise ValueError(f"{name} contains a negative value")
    return gauge


def _validate_compression_precision(circuit: CircuitPEPSSimpleUpdate) -> None:
    validate_numpy_complex128_peps(
        psi=circuit._psi,
        gauges=circuit.gauges,
    )
    for index, gauge in circuit.gauges.items():
        _validate_float64_gauge(gauge, name=f"gauge {index!r}")


def validate_tree_compression_circuit(circuit) -> None:
    """Validate the c128/f64 carrier lane before exact construction."""

    if not isinstance(circuit, CircuitPEPSSimpleUpdate):
        raise TypeError("circuit must be a CircuitPEPSSimpleUpdate")
    _validate_compression_precision(circuit)


@dataclass(frozen=True)
class _SplitOptions:
    max_bond: int | None
    cutoff: float
    cutoff_mode: str
    method: str
    renorm: bool
    absorb: None
    smudge: float
    power: float
    stripped_keys: tuple[str, ...]


def _validated_split_options(
    circuit: CircuitPEPSSimpleUpdate,
) -> _SplitOptions:
    options = dict(circuit.gate_opts)
    unknown = set(options) - (
        _ALLOWED_HIGH_LEVEL_OPTIONS | _STRIPPED_HIGH_LEVEL_OPTIONS
    )
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown gate_opts keys: {names}")
    stripped = tuple(
        key for key in ("contract", "propagate_tags") if key in options
    )
    for key in stripped:
        options.pop(key)
    max_bond = _require_positive_integer_or_none(
        options.get("max_bond"),
        name="gate_opts['max_bond']",
    )
    cutoff = finite_float64_scalar(
        options.get("cutoff", 0.0),
        name="gate_opts['cutoff']",
    )
    if cutoff != 0.0:
        raise ValueError("gate_opts['cutoff'] must be exactly zero")
    cutoff_mode = options.get("cutoff_mode")
    if cutoff_mode != "rel":
        raise ValueError("gate_opts['cutoff_mode'] must be 'rel'")
    method = options.get("method")
    if method != "svd":
        raise ValueError("gate_opts['method'] must be 'svd'")
    renorm = options.get("renorm")
    if renorm is not False:
        raise ValueError("gate_opts['renorm'] must be exactly False")
    absorb = options.get("absorb")
    if absorb is not None:
        raise ValueError("gate_opts['absorb'] must be None or absent")
    smudge = finite_float64_scalar(
        options.get("smudge"),
        name="gate_opts['smudge']",
    )
    if smudge != 1e-12:
        raise ValueError("gate_opts['smudge'] must be exactly 1e-12")
    power = finite_float64_scalar(
        options.get("power", 1.0),
        name="gate_opts['power']",
    )
    if power != 1.0:
        raise ValueError("gate_opts['power'] must be exactly 1.0")
    if circuit._equilibrate_every is not None:
        raise ValueError("compression requires equilibrate_every=None")
    return _SplitOptions(
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        method=method,
        renorm=renorm,
        absorb=absorb,
        smudge=smudge,
        power=power,
        stripped_keys=stripped,
    )


@dataclass(frozen=True)
class TreeCompressionGaugeRecord:
    """One selected gauge and any exact-zero materialization before a split."""

    graph_edge: tuple[object, object]
    bond_index: str
    position: str
    had_exact_zero: bool
    materialized_into_full_candidate: bool
    present_after_zero_preprocessing: bool
    strictly_positive_after_zero_preprocessing: bool
    dtype: str = "float64"

    def __post_init__(self) -> None:
        edge = _require_edge(self.graph_edge, name="graph_edge")
        bond = _require_nonempty_string(self.bond_index, name="bond_index")
        position = _require_nonempty_string(self.position, name="position")
        if position not in ("inner", "outer"):
            raise ValueError("position must be 'inner' or 'outer'")
        had_zero = _require_bool(
            self.had_exact_zero,
            name="had_exact_zero",
        )
        materialized = _require_bool(
            self.materialized_into_full_candidate,
            name="materialized_into_full_candidate",
        )
        present = _require_bool(
            self.present_after_zero_preprocessing,
            name="present_after_zero_preprocessing",
        )
        positive = _require_bool(
            self.strictly_positive_after_zero_preprocessing,
            name="strictly_positive_after_zero_preprocessing",
        )
        if materialized != had_zero:
            raise ValueError("exact-zero materialization flag is inconsistent")
        if had_zero:
            if present or positive:
                raise ValueError(
                    "materialized zero gauge must leave the store"
                )
        elif not present or not positive:
            raise ValueError(
                "retained selected gauge must be strictly positive"
            )
        if self.dtype != "float64":
            raise ValueError("selected gauge dtype must be float64")
        object.__setattr__(self, "graph_edge", edge)
        object.__setattr__(self, "bond_index", bond)
        object.__setattr__(self, "position", position)


@dataclass(frozen=True)
class TreeCompressionSplitRecord:
    """One raw identity split, optionally with an uncapped local shadow."""

    split_index: int
    edge: tuple[object, object]
    bond_index_before: str
    bond_index_after: str
    exact_precompression_bond: int
    kept_bond_dimension: int
    configured_max_bond: int | None
    configured_cutoff: float
    configured_cutoff_mode: str
    configured_method: str
    configured_renorm: bool
    configured_absorb: None
    configured_smudge: float
    configured_power: float
    low_level_contract: str
    identity_matrix_sha256: str
    stripped_high_level_keys: tuple[str, ...]
    selected_gauges: tuple[TreeCompressionGaugeRecord, ...]
    smudge_actually_used: bool
    pre_split_state_sha256: str
    shadow_evidence_enabled: bool
    shadow_pre_split_state_sha256: str | None
    full_singular_values: tuple[float, ...] | None
    kept_singular_values: tuple[float, ...] | None
    full_bond_dimension: int | None
    discarded_squared_weight: float | None
    discarded_fraction: float | None
    cause: str
    dimension_reduced: bool | None
    positive_discarded_weight: bool
    positive_discarded_weight_threshold: float
    physical_gate_count_before: int
    physical_gate_count_after: int
    info_mapping_was_fresh_and_empty: bool = True
    not_a_global_error_bound: bool = True

    def __post_init__(self) -> None:
        split_index = _require_nonnegative_integer(
            self.split_index,
            name="split_index",
        )
        edge = _require_edge(self.edge, name="edge")
        bond_before = _require_nonempty_string(
            self.bond_index_before,
            name="bond_index_before",
        )
        bond_after = _require_nonempty_string(
            self.bond_index_after,
            name="bond_index_after",
        )
        exact_bond = _require_positive_integer(
            self.exact_precompression_bond,
            name="exact_precompression_bond",
        )
        kept_bond = _require_positive_integer(
            self.kept_bond_dimension,
            name="kept_bond_dimension",
        )
        max_bond = _require_positive_integer_or_none(
            self.configured_max_bond,
            name="configured_max_bond",
        )
        cutoff = finite_float64_scalar(
            self.configured_cutoff,
            name="configured_cutoff",
        )
        if cutoff != 0.0:
            raise ValueError("configured_cutoff must be exactly zero")
        if self.configured_cutoff_mode != "rel":
            raise ValueError("configured_cutoff_mode must be 'rel'")
        if self.configured_method != "svd":
            raise ValueError("configured_method must be 'svd'")
        if self.configured_renorm is not False:
            raise ValueError("configured_renorm must be exactly False")
        if self.configured_absorb is not None:
            raise ValueError("configured_absorb must be None")
        smudge = finite_float64_scalar(
            self.configured_smudge,
            name="configured_smudge",
        )
        if smudge != 1e-12:
            raise ValueError("configured_smudge must be exactly 1e-12")
        power = finite_float64_scalar(
            self.configured_power,
            name="configured_power",
        )
        if power != 1.0:
            raise ValueError("configured_power must be exactly 1.0")
        if self.low_level_contract != "reduce-split":
            raise ValueError("low_level_contract must be 'reduce-split'")
        identity_hash = _require_sha256(
            self.identity_matrix_sha256,
            name="identity_matrix_sha256",
        )
        if identity_hash != _IDENTITY_2Q_SHA256:
            raise ValueError("identity matrix hash is inconsistent")
        stripped = tuple(self.stripped_high_level_keys)
        if any(key not in _STRIPPED_HIGH_LEVEL_OPTIONS for key in stripped):
            raise ValueError(
                "stripped_high_level_keys contains an unknown key"
            )
        if len(set(stripped)) != len(stripped):
            raise ValueError("stripped_high_level_keys contains duplicates")
        selected = tuple(self.selected_gauges)
        if any(
            not isinstance(row, TreeCompressionGaugeRecord) for row in selected
        ):
            raise TypeError(
                "selected_gauges must contain TreeCompressionGaugeRecord"
            )
        selected_edges = tuple(row.graph_edge for row in selected)
        if len({frozenset(item) for item in selected_edges}) != len(
            selected_edges
        ):
            raise ValueError("selected_gauges maps two keys to one graph edge")
        smudge_used = _require_bool(
            self.smudge_actually_used,
            name="smudge_actually_used",
        )
        expected_smudge = any(
            row.position == "outer" and row.present_after_zero_preprocessing
            for row in selected
        )
        if smudge_used != expected_smudge:
            raise ValueError("smudge_actually_used is inconsistent")
        pre_hash = _require_sha256(
            self.pre_split_state_sha256,
            name="pre_split_state_sha256",
        )
        evidence = _require_bool(
            self.shadow_evidence_enabled,
            name="shadow_evidence_enabled",
        )
        positive_threshold = finite_float64_scalar(
            self.positive_discarded_weight_threshold,
            name="positive_discarded_weight_threshold",
        )
        if positive_threshold != _POSITIVE_TAIL_THRESHOLD:
            raise ValueError("positive discarded-weight threshold changed")
        positive = _require_bool(
            self.positive_discarded_weight,
            name="positive_discarded_weight",
        )
        cause = _require_nonempty_string(self.cause, name="cause")
        if evidence:
            shadow_hash = _require_sha256(
                self.shadow_pre_split_state_sha256,
                name="shadow_pre_split_state_sha256",
            )
            if shadow_hash != pre_hash:
                raise ValueError(
                    "shadow did not start from the pre-split state"
                )
            full = _checked_spectrum(
                self.full_singular_values,
                name="full_singular_values",
            )
            kept = _checked_spectrum(
                self.kept_singular_values,
                name="kept_singular_values",
            )
            full_bond = _require_positive_integer(
                self.full_bond_dimension,
                name="full_bond_dimension",
            )
            if full_bond != len(full):
                raise ValueError("full_bond_dimension disagrees with spectrum")
            if kept_bond != len(kept):
                raise ValueError("kept_bond_dimension disagrees with spectrum")
            expected_keep = (
                full_bond if max_bond is None else min(full_bond, max_bond)
            )
            if kept_bond != expected_keep:
                raise ValueError("kept bond disagrees with configured cap")
            if not np.allclose(
                np.asarray(kept, dtype=np.float64),
                np.asarray(full[:expected_keep], dtype=np.float64),
                rtol=NUMERICAL_TOLERANCE,
                atol=NUMERICAL_TOLERANCE,
            ):
                raise ValueError("kept spectrum is not the uncapped prefix")
            full_array = np.asarray(full, dtype=np.float64)
            pre_weight = float(np.sum(np.square(full_array)))
            if not math.isfinite(pre_weight) or pre_weight <= 0.0:
                raise ValueError("uncapped shadow has nonpositive weight")
            expected_discarded = float(
                np.sum(np.square(full_array[expected_keep:]))
            )
            discarded = finite_float64_scalar(
                self.discarded_squared_weight,
                name="discarded_squared_weight",
            )
            fraction = finite_float64_scalar(
                self.discarded_fraction,
                name="discarded_fraction",
            )
            if not _float_matches(discarded, expected_discarded):
                raise ValueError("discarded_squared_weight is inconsistent")
            if not _float_matches(fraction, expected_discarded / pre_weight):
                raise ValueError("discarded_fraction is inconsistent")
            expected_reduced = expected_keep < full_bond
            reduced = _require_bool(
                self.dimension_reduced,
                name="dimension_reduced",
            )
            if reduced != expected_reduced:
                raise ValueError("dimension_reduced is inconsistent")
            expected_cause = "max_bond" if expected_reduced else "none"
            if cause != expected_cause:
                raise ValueError("truncation cause is inconsistent")
            if positive != (expected_discarded > positive_threshold):
                raise ValueError("positive_discarded_weight is inconsistent")
        else:
            if self.shadow_pre_split_state_sha256 is not None:
                raise ValueError("no-shadow row cannot bind a shadow state")
            if self.full_singular_values is not None:
                raise ValueError(
                    "no-shadow row cannot contain a full spectrum"
                )
            if self.kept_singular_values is not None:
                raise ValueError(
                    "no-shadow row cannot contain a kept spectrum"
                )
            if self.full_bond_dimension is not None:
                raise ValueError("no-shadow row cannot contain a full bond")
            if self.discarded_squared_weight is not None:
                raise ValueError("no-shadow row cannot contain a tail weight")
            if self.discarded_fraction is not None:
                raise ValueError(
                    "no-shadow row cannot contain a tail fraction"
                )
            if self.dimension_reduced is not None:
                raise ValueError(
                    "no-shadow row cannot claim dimension reduction"
                )
            if cause != _NO_SHADOW_CAUSE:
                raise ValueError("no-shadow row has an invalid cause")
            if positive:
                raise ValueError("no-shadow row cannot claim a positive tail")
        before_gates = _require_nonnegative_integer(
            self.physical_gate_count_before,
            name="physical_gate_count_before",
        )
        after_gates = _require_nonnegative_integer(
            self.physical_gate_count_after,
            name="physical_gate_count_after",
        )
        if before_gates != after_gates:
            raise ValueError("identity compression appended a physical gate")
        if not _require_bool(
            self.info_mapping_was_fresh_and_empty,
            name="info_mapping_was_fresh_and_empty",
        ):
            raise ValueError("split info mapping was not fresh and empty")
        if not _require_bool(
            self.not_a_global_error_bound,
            name="not_a_global_error_bound",
        ):
            raise ValueError("compression row cannot claim a global bound")
        object.__setattr__(self, "split_index", split_index)
        object.__setattr__(self, "edge", edge)
        object.__setattr__(self, "bond_index_before", bond_before)
        object.__setattr__(self, "bond_index_after", bond_after)
        object.__setattr__(self, "exact_precompression_bond", exact_bond)
        object.__setattr__(self, "kept_bond_dimension", kept_bond)
        object.__setattr__(self, "configured_max_bond", max_bond)
        object.__setattr__(self, "configured_cutoff", cutoff)
        object.__setattr__(self, "configured_smudge", smudge)
        object.__setattr__(self, "configured_power", power)
        object.__setattr__(self, "identity_matrix_sha256", identity_hash)
        object.__setattr__(self, "stripped_high_level_keys", stripped)
        object.__setattr__(self, "selected_gauges", selected)
        object.__setattr__(self, "pre_split_state_sha256", pre_hash)


@dataclass(frozen=True)
class TreeCompressionLedger:
    """Separate local compression diagnostics for one exact construction."""

    compression_revision: str
    construction_epoch_before: int
    construction_epoch_after: int
    routed_edge_order: tuple[tuple[object, object], ...]
    split_records: tuple[TreeCompressionSplitRecord, ...]
    configured_max_bond: int | None
    configured_cutoff: float
    configured_cutoff_mode: str
    configured_method: str
    configured_renorm: bool
    configured_absorb: None
    configured_smudge: float
    configured_power: float
    low_level_contract: str
    shadow_evidence_enabled: bool
    positive_discarded_event_count: int
    dimension_reduction_event_count: int | None
    total_discarded_squared_weight_diagnostic_only: float | None
    any_smudge_actually_used: bool
    physical_gate_count_before: int
    physical_gate_count_after: int
    product_maps_reset_to_one_on_commit: bool = True
    counterfactual_lifetime_product_only: bool = True
    not_a_global_error_bound: bool = True

    def __post_init__(self) -> None:
        revision = _require_nonempty_string(
            self.compression_revision,
            name="compression_revision",
        )
        if revision != _COMPRESSION_REVISION:
            raise ValueError("unknown compression revision")
        epoch_before = _require_nonnegative_integer(
            self.construction_epoch_before,
            name="construction_epoch_before",
        )
        epoch_after = _require_nonnegative_integer(
            self.construction_epoch_after,
            name="construction_epoch_after",
        )
        if epoch_after != epoch_before + 1:
            raise ValueError("construction epoch did not increment once")
        route = tuple(
            _require_edge(edge, name=f"routed_edge_order[{index}]")
            for index, edge in enumerate(tuple(self.routed_edge_order))
        )
        if len({frozenset(edge) for edge in route}) != len(route):
            raise ValueError("routed_edge_order contains duplicate edges")
        records = tuple(self.split_records)
        if any(
            not isinstance(row, TreeCompressionSplitRecord) for row in records
        ):
            raise TypeError(
                "split_records must contain TreeCompressionSplitRecord"
            )
        if tuple(row.split_index for row in records) != tuple(
            range(len(records))
        ):
            raise ValueError("split records are not contiguous and ordered")
        if tuple(row.edge for row in records) != route:
            raise ValueError("split records disagree with routed-edge order")
        max_bond = _require_positive_integer_or_none(
            self.configured_max_bond,
            name="configured_max_bond",
        )
        cutoff = finite_float64_scalar(
            self.configured_cutoff,
            name="configured_cutoff",
        )
        if cutoff != 0.0:
            raise ValueError("configured_cutoff must be exactly zero")
        if self.configured_cutoff_mode != "rel":
            raise ValueError("configured_cutoff_mode must be 'rel'")
        if self.configured_method != "svd":
            raise ValueError("configured_method must be 'svd'")
        if self.configured_renorm is not False:
            raise ValueError("configured_renorm must be False")
        if self.configured_absorb is not None:
            raise ValueError("configured_absorb must be None")
        smudge = finite_float64_scalar(
            self.configured_smudge,
            name="configured_smudge",
        )
        if smudge != 1e-12:
            raise ValueError("configured_smudge must be exactly 1e-12")
        power = finite_float64_scalar(
            self.configured_power,
            name="configured_power",
        )
        if power != 1.0:
            raise ValueError("configured_power must be exactly 1.0")
        if self.low_level_contract != "reduce-split":
            raise ValueError("low_level_contract must be 'reduce-split'")
        for row in records:
            if (
                row.configured_max_bond != max_bond
                or row.configured_cutoff != cutoff
                or row.configured_cutoff_mode != self.configured_cutoff_mode
                or row.configured_method != self.configured_method
                or row.configured_renorm != self.configured_renorm
                or row.configured_absorb is not self.configured_absorb
                or row.configured_smudge != smudge
                or row.configured_power != power
                or row.low_level_contract != self.low_level_contract
            ):
                raise ValueError(
                    "split row disagrees with ledger configuration"
                )
        evidence = _require_bool(
            self.shadow_evidence_enabled,
            name="shadow_evidence_enabled",
        )
        if any(row.shadow_evidence_enabled != evidence for row in records):
            raise ValueError("split row shadow mode disagrees with ledger")
        expected_positive = sum(
            row.positive_discarded_weight for row in records
        )
        positive_count = _require_nonnegative_integer(
            self.positive_discarded_event_count,
            name="positive_discarded_event_count",
        )
        if positive_count != expected_positive:
            raise ValueError("positive event count is inconsistent")
        if evidence:
            reduction_count = _require_nonnegative_integer(
                self.dimension_reduction_event_count,
                name="dimension_reduction_event_count",
            )
            if reduction_count != sum(
                row.dimension_reduced for row in records
            ):
                raise ValueError("dimension reduction count is inconsistent")
            expected_total = math.fsum(
                row.discarded_squared_weight for row in records
            )
            total = finite_float64_scalar(
                self.total_discarded_squared_weight_diagnostic_only,
                name="total_discarded_squared_weight_diagnostic_only",
            )
            if not _float_matches(total, expected_total):
                raise ValueError(
                    "total discarded squared weight is inconsistent"
                )
        else:
            if self.dimension_reduction_event_count is not None:
                raise ValueError("no-shadow ledger cannot count reductions")
            if self.total_discarded_squared_weight_diagnostic_only is not None:
                raise ValueError(
                    "no-shadow ledger cannot sum discarded weight"
                )
            reduction_count = None
            total = None
        smudge_used = _require_bool(
            self.any_smudge_actually_used,
            name="any_smudge_actually_used",
        )
        if smudge_used != any(row.smudge_actually_used for row in records):
            raise ValueError("aggregate smudge use is inconsistent")
        gates_before = _require_nonnegative_integer(
            self.physical_gate_count_before,
            name="physical_gate_count_before",
        )
        gates_after = _require_nonnegative_integer(
            self.physical_gate_count_after,
            name="physical_gate_count_after",
        )
        if gates_before != gates_after:
            raise ValueError("compression changed physical gate history")
        if any(
            row.physical_gate_count_before != gates_before
            or row.physical_gate_count_after != gates_before
            for row in records
        ):
            raise ValueError("split gate counts disagree with the ledger")
        if not _require_bool(
            self.product_maps_reset_to_one_on_commit,
            name="product_maps_reset_to_one_on_commit",
        ):
            raise ValueError("compression must reset construction products")
        if not _require_bool(
            self.counterfactual_lifetime_product_only,
            name="counterfactual_lifetime_product_only",
        ):
            raise ValueError("lifetime product cannot be an actual bond bound")
        if not _require_bool(
            self.not_a_global_error_bound,
            name="not_a_global_error_bound",
        ):
            raise ValueError("compression ledger cannot claim a global bound")
        object.__setattr__(self, "compression_revision", revision)
        object.__setattr__(self, "construction_epoch_before", epoch_before)
        object.__setattr__(self, "construction_epoch_after", epoch_after)
        object.__setattr__(self, "routed_edge_order", route)
        object.__setattr__(self, "split_records", records)
        object.__setattr__(self, "configured_max_bond", max_bond)
        object.__setattr__(self, "configured_cutoff", cutoff)
        object.__setattr__(self, "configured_smudge", smudge)
        object.__setattr__(self, "configured_power", power)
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
        object.__setattr__(self, "physical_gate_count_before", gates_before)
        object.__setattr__(self, "physical_gate_count_after", gates_after)


@dataclass(frozen=True)
class TreeCompressionExecutionResult:
    """Independently owned compressed candidate plus its separate ledger."""

    circuit: CircuitPEPSSimpleUpdate
    ledger: TreeCompressionLedger

    def __post_init__(self) -> None:
        if not isinstance(self.circuit, CircuitPEPSSimpleUpdate):
            raise TypeError("circuit must be a CircuitPEPSSimpleUpdate")
        if not isinstance(self.ledger, TreeCompressionLedger):
            raise TypeError("ledger must be a TreeCompressionLedger")
        _validate_compression_precision(self.circuit)
        if len(self.circuit._gates) != self.ledger.physical_gate_count_after:
            raise ValueError("result gate history disagrees with ledger")


@dataclass(frozen=True)
class _SelectedGauge:
    graph_edge: tuple[object, object]
    bond_index: str
    position: str


def _site_rank(circuit: CircuitPEPSSimpleUpdate) -> dict[object, int]:
    return {site: index for index, site in enumerate(circuit.sites)}


def _canonical_edge(edge, *, rank) -> tuple[object, object]:
    left, right = _require_edge(edge, name="edge")
    return tuple(sorted((left, right), key=rank.__getitem__))


def _declared_bond_map(
    circuit: CircuitPEPSSimpleUpdate,
) -> tuple[
    dict[str, tuple[object, object]],
    dict[frozenset, str],
]:
    rank = _site_rank(circuit)
    by_index = {}
    by_edge = {}
    for declared in circuit.edges:
        edge = _canonical_edge(declared, rank=rank)
        key = frozenset(edge)
        if key in by_edge:
            raise ValueError("circuit contains a duplicate declared edge")
        bond = circuit._psi.bond(*edge)
        if bond in by_index:
            raise ValueError("one bond index maps to multiple declared edges")
        by_index[bond] = edge
        by_edge[key] = bond
    return by_index, by_edge


def _selected_gauges_for_edge(
    circuit: CircuitPEPSSimpleUpdate,
    edge,
) -> tuple[_SelectedGauge, ...]:
    rank = _site_rank(circuit)
    canonical = _canonical_edge(edge, rank=rank)
    by_index, by_edge = _declared_bond_map(circuit)
    selected_bond = by_edge.get(frozenset(canonical))
    if selected_bond is None:
        raise ValueError("compression edge is not a declared graph edge")
    site_tags = tuple(circuit._psi.site_tag(site) for site in canonical)
    tids = circuit._psi._get_tids_from_tags(site_tags, "any")
    if len(tids) != 2:
        raise ValueError("compression edge must select exactly two tensors")
    tn_where = circuit._psi._select_tids(tids)
    inner = set(tn_where.inner_inds())
    outer = set(tn_where.outer_inds())
    if selected_bond not in inner:
        raise ValueError("selected graph bond is not the local inner bond")
    selected_indices = (inner | outer) & set(circuit.gauges)
    rows = []
    for index in selected_indices:
        graph_edge = by_index.get(index)
        if graph_edge is None:
            raise ValueError(
                "a selected gauge key does not map to one declared graph edge"
            )
        if index in inner and index in outer:
            raise ValueError("selected gauge is both inner and outer")
        rows.append(
            _SelectedGauge(
                graph_edge=graph_edge,
                bond_index=index,
                position="inner" if index in inner else "outer",
            )
        )
    rows.sort(
        key=lambda row: (
            rank[row.graph_edge[0]],
            rank[row.graph_edge[1]],
        )
    )
    if len({row.bond_index for row in rows}) != len(rows):
        raise ValueError("selected gauge enumeration contains duplicate keys")
    return tuple(rows)


def _preprocess_selected_zero_gauges(
    circuit: CircuitPEPSSimpleUpdate,
    edge,
) -> tuple[TreeCompressionGaugeRecord, ...]:
    selected = _selected_gauges_for_edge(circuit, edge)
    records = []
    for row in selected:
        gauge = _validate_float64_gauge(
            circuit.gauges[row.bond_index],
            name=f"selected gauge {row.bond_index!r}",
        )
        had_zero = bool(np.any(gauge == 0.0))
        if had_zero:
            circuit._psi.gauge_simple_insert(
                {row.bond_index: gauge},
                remove=False,
                smudge=0.0,
                power=1.0,
            )
            del circuit.gauges[row.bond_index]
            present = False
            positive = False
        else:
            present = True
            positive = bool(np.all(gauge > 0.0))
            if not positive:
                raise ValueError("selected retained gauge is not positive")
        records.append(
            TreeCompressionGaugeRecord(
                graph_edge=row.graph_edge,
                bond_index=row.bond_index,
                position=row.position,
                had_exact_zero=had_zero,
                materialized_into_full_candidate=had_zero,
                present_after_zero_preprocessing=present,
                strictly_positive_after_zero_preprocessing=positive,
            )
        )
    _validate_compression_precision(circuit)
    return tuple(records)


def _raw_identity_split(
    circuit: CircuitPEPSSimpleUpdate,
    edge,
    *,
    options: _SplitOptions,
    max_bond: int | None,
) -> tuple[str, tuple[float, ...]]:
    info = {}
    circuit._psi.gate_simple_(
        _IDENTITY_2Q.copy(),
        tuple(edge),
        circuit.gauges,
        max_bond=max_bond,
        cutoff=options.cutoff,
        cutoff_mode=options.cutoff_mode,
        method=options.method,
        renorm=options.renorm,
        absorb=options.absorb,
        smudge=options.smudge,
        power=options.power,
        contract="reduce-split",
        info=info,
    )
    if len(info) != 1:
        raise ValueError("raw split info must contain exactly one spectrum")
    ((info_key, raw_spectrum),) = info.items()
    if (
        not isinstance(info_key, tuple)
        or len(info_key) != 2
        or info_key[0] != "singular_values"
    ):
        raise ValueError("raw split info has an unexpected key")
    bond = circuit._psi.bond(*tuple(edge))
    if info_key[1] != bond:
        raise ValueError("raw split info bond disagrees with the PEPS")
    _validate_compression_precision(circuit)
    if bond not in circuit.gauges:
        raise ValueError("raw split did not emit a fresh inner gauge")
    gauge = _validate_float64_gauge(
        circuit.gauges[bond],
        name=f"raw split gauge {bond!r}",
    )
    spectrum = _checked_spectrum(
        tuple(float(value) for value in np.asarray(raw_spectrum)),
        name="raw split info spectrum",
    )
    if not np.array_equal(
        gauge,
        np.asarray(spectrum, dtype=np.float64),
    ):
        raise ValueError("raw split gauge disagrees with its info spectrum")
    return bond, spectrum


def _validate_construction_rows(
    *,
    circuit: CircuitPEPSSimpleUpdate,
    construction_edge_bonds,
) -> tuple[EdgeBondUpdate, ...]:
    rows = tuple(construction_edge_bonds)
    if any(not isinstance(row, EdgeBondUpdate) for row in rows):
        raise TypeError("construction_edge_bonds must contain EdgeBondUpdate")
    graph_keys = {frozenset(edge) for edge in circuit.edges}
    row_keys = {frozenset(row.site_edge) for row in rows}
    if row_keys != graph_keys or len(row_keys) != len(rows):
        raise ValueError("construction edge ledger does not cover the graph")
    for row in rows:
        if row.compressed:
            raise ValueError("exact construction row cannot be compressed")
        if row.refactor_operator_schmidt_factor != 1:
            raise ValueError("compression experiment requires Q=I refactor")
        if row.refactor_operator_schmidt_product_after != (
            row.refactor_operator_schmidt_product_before
        ):
            raise ValueError("refactor product changed in a Q=I construction")
        expected_pepo = row.routed_rank_product_before * row.pepo_rank_factor
        if row.routed_rank_product_after != expected_pepo:
            raise ValueError(
                "PEPO-only routed-rank product contains a foreign factor"
            )
        if row.total_bond_growth_product_before != (
            row.routed_rank_product_before
            * row.refactor_operator_schmidt_product_before
        ):
            raise ValueError(
                "construction total-before product is inconsistent"
            )
        if row.total_bond_growth_product_after != (
            row.routed_rank_product_after
            * row.refactor_operator_schmidt_product_after
        ):
            raise ValueError(
                "construction total-after product is inconsistent"
            )
        if row.state_bond_after != row.predicted_state_bond_after:
            raise ValueError("construction row has an unexpected bond")
    return rows


def _execute_compression_split(
    *,
    candidate,
    construction_row,
    split_index,
    edge,
    options,
    evidence,
    gate_count,
    stage_span,
    ownership_callback=None,
    ownership_context_roots=(),
    ownership_context_roles=(),
    construction_epoch=None,
    compression_ledger_in_progress=(),
):
    """Execute and describe one routed-edge identity split."""

    bond_before = candidate._psi.bond(*edge)
    exact_bond = int(candidate._psi.ind_size(bond_before))
    if exact_bond != construction_row.state_bond_after:
        raise ValueError(
            "current routed bond differs from exact construction ledger"
        )
    gauge_records = _preprocess_selected_zero_gauges(candidate, edge)
    pre_hash = _raw_state_sha256(candidate)
    smudge_used = any(
        row.position == "outer" and row.present_after_zero_preprocessing
        for row in gauge_records
    )
    if evidence:
        with stage_span(f"uncapped_shadow_replay:{split_index}"):
            shadow = _independent_circuit_copy(candidate)
            if ownership_callback is not None:
                live_roots = ownership_context_roots + (
                    candidate,
                    compression_ledger_in_progress,
                    shadow,
                )
                live_roles = ownership_context_roles + (
                    "exact_construction_candidate",
                    "compression_ledger_in_progress",
                    "evidence_shadow",
                )
                _emit_ownership_event(
                    ownership_callback,
                    "acquire",
                    live_roots,
                    scope="compression",
                    checkpoint="shadow_copy",
                    root_roles=live_roles,
                    transition_roles=("evidence_shadow",),
                    evidence_only=True,
                    construction_epoch=construction_epoch,
                    split_index=split_index,
                )
                _emit_ownership_event(
                    ownership_callback,
                    "sample",
                    live_roots,
                    scope="compression",
                    checkpoint="shadow_copy",
                    root_roles=live_roles,
                    evidence_only=True,
                    construction_epoch=construction_epoch,
                    split_index=split_index,
                )
            shadow_hash = _raw_state_sha256(shadow)
            if shadow_hash != pre_hash:
                raise ValueError(
                    "uncapped shadow differs from immediate pre-split state"
                )
            _, full_spectrum = _raw_identity_split(
                shadow,
                edge,
                options=options,
                max_bond=None,
            )
            if ownership_callback is not None:
                replay_ledger = (shadow_hash, full_spectrum)
                replay_roots = ownership_context_roots + (
                    candidate,
                    compression_ledger_in_progress,
                    shadow,
                    replay_ledger,
                )
                replay_roles = ownership_context_roles + (
                    "exact_construction_candidate",
                    "compression_ledger_in_progress",
                    "evidence_shadow",
                    "shadow_replay_ledger_in_progress",
                )
                _emit_ownership_event(
                    ownership_callback,
                    "sample",
                    replay_roots,
                    scope="compression",
                    checkpoint="shadow_post_replay",
                    root_roles=replay_roles,
                    evidence_only=True,
                    construction_epoch=construction_epoch,
                    split_index=split_index,
                )
                _emit_ownership_event(
                    ownership_callback,
                    "sample",
                    replay_roots,
                    scope="compression",
                    checkpoint="shadow_pre_release",
                    root_roles=replay_roles,
                    evidence_only=True,
                    construction_epoch=construction_epoch,
                    split_index=split_index,
                )
                _emit_ownership_event(
                    ownership_callback,
                    "release",
                    ownership_context_roots
                    + (
                        candidate,
                        compression_ledger_in_progress,
                        replay_ledger,
                    ),
                    scope="compression",
                    checkpoint="shadow_release",
                    root_roles=ownership_context_roles
                    + (
                        "exact_construction_candidate",
                        "compression_ledger_in_progress",
                        "shadow_replay_ledger_in_progress",
                    ),
                    transition_roles=("evidence_shadow",),
                    evidence_only=True,
                    construction_epoch=construction_epoch,
                    split_index=split_index,
                )
                del live_roots, replay_roots, replay_ledger
            del shadow
    else:
        shadow_hash = None
        full_spectrum = None
    bond_after, kept_spectrum = _raw_identity_split(
        candidate,
        edge,
        options=options,
        max_bond=options.max_bond,
    )
    kept_bond = int(candidate._psi.ind_size(bond_after))
    if len(kept_spectrum) != kept_bond:
        raise ValueError("kept split spectrum disagrees with bond size")
    if evidence:
        full_bond = len(full_spectrum)
        expected_keep = (
            full_bond
            if options.max_bond is None
            else min(full_bond, options.max_bond)
        )
        if kept_bond != expected_keep:
            raise ValueError("candidate split does not obey the cap")
        full_array = np.asarray(full_spectrum, dtype=np.float64)
        pre_weight = float(np.sum(np.square(full_array)))
        if not math.isfinite(pre_weight) or pre_weight <= 0.0:
            raise ValueError("uncapped shadow split weight is nonpositive")
        discarded = float(np.sum(np.square(full_array[expected_keep:])))
        discarded_fraction = discarded / pre_weight
        reduced = expected_keep < full_bond
        cause = "max_bond" if reduced else "none"
        positive = discarded > _POSITIVE_TAIL_THRESHOLD
        recorded_kept_spectrum = kept_spectrum
    else:
        full_bond = None
        discarded = None
        discarded_fraction = None
        reduced = None
        cause = _NO_SHADOW_CAUSE
        positive = False
        recorded_kept_spectrum = None
    return TreeCompressionSplitRecord(
        split_index=split_index,
        edge=edge,
        bond_index_before=bond_before,
        bond_index_after=bond_after,
        exact_precompression_bond=exact_bond,
        kept_bond_dimension=kept_bond,
        configured_max_bond=options.max_bond,
        configured_cutoff=options.cutoff,
        configured_cutoff_mode=options.cutoff_mode,
        configured_method=options.method,
        configured_renorm=options.renorm,
        configured_absorb=options.absorb,
        configured_smudge=options.smudge,
        configured_power=options.power,
        low_level_contract="reduce-split",
        identity_matrix_sha256=_IDENTITY_2Q_SHA256,
        stripped_high_level_keys=options.stripped_keys,
        selected_gauges=gauge_records,
        smudge_actually_used=smudge_used,
        pre_split_state_sha256=pre_hash,
        shadow_evidence_enabled=evidence,
        shadow_pre_split_state_sha256=shadow_hash,
        full_singular_values=full_spectrum,
        kept_singular_values=recorded_kept_spectrum,
        full_bond_dimension=full_bond,
        discarded_squared_weight=discarded,
        discarded_fraction=discarded_fraction,
        cause=cause,
        dimension_reduced=reduced,
        positive_discarded_weight=positive,
        positive_discarded_weight_threshold=_POSITIVE_TAIL_THRESHOLD,
        physical_gate_count_before=gate_count,
        physical_gate_count_after=len(candidate._gates),
    )


def _execute_tree_identity_compression(
    circuit,
    *,
    construction_edge_bonds,
    routing_tree_edges,
    construction_epoch,
    shadow_evidence=False,
    routed_edge_order=None,
    copy_input,
    span_factory=None,
    ownership_callback=None,
    ownership_context_roots=(),
    ownership_context_roles=(),
) -> TreeCompressionExecutionResult:
    """Compress routed exact-PEPO bonds on an independent candidate.

    ``routed_edge_order`` is normally omitted.  If supplied for a corruption
    test it must match the exact construction ledger byte-for-byte; callers
    cannot silently select a different route.
    """

    stage_span = _coerce_stage_span_factory(span_factory)
    if ownership_callback is not None:
        _require_optional_ownership_callback(ownership_callback)
        ownership_context_roots = tuple(ownership_context_roots)
        ownership_context_roles = tuple(ownership_context_roles)
        if len(ownership_context_roots) != len(ownership_context_roles):
            raise ValueError(
                "ownership context roots and roles differ in length"
            )
    if not isinstance(circuit, CircuitPEPSSimpleUpdate):
        raise TypeError("circuit must be a CircuitPEPSSimpleUpdate")
    evidence = _require_bool(shadow_evidence, name="shadow_evidence")
    epoch = _require_nonnegative_integer(
        construction_epoch,
        name="construction_epoch",
    )
    copy_input = _require_bool(copy_input, name="copy_input")
    candidate = _independent_circuit_copy(circuit) if copy_input else circuit
    _validate_compression_precision(candidate)
    options = _validated_split_options(candidate)
    rows = _validate_construction_rows(
        circuit=candidate,
        construction_edge_bonds=construction_edge_bonds,
    )
    canonical_route = tuple(row.site_edge for row in rows if row.routed)
    tree_edges = tuple(
        _require_edge(edge, name="routing_tree_edge")
        for edge in routing_tree_edges
    )
    if {frozenset(edge) for edge in canonical_route} != {
        frozenset(edge) for edge in tree_edges
    }:
        raise ValueError("construction routed rows disagree with routing tree")
    if len({frozenset(edge) for edge in tree_edges}) != len(tree_edges):
        raise ValueError("routing tree contains duplicate edges")
    if routed_edge_order is not None:
        supplied_route = tuple(
            _require_edge(edge, name="routed_edge_order")
            for edge in routed_edge_order
        )
        if supplied_route != canonical_route:
            raise ValueError(
                "supplied routed-edge order differs from construction ledger"
            )
    gate_count = len(candidate._gates)
    split_records = []
    construction_by_edge = {frozenset(row.site_edge): row for row in rows}
    for split_index, edge in enumerate(canonical_route):
        construction_row = construction_by_edge[frozenset(edge)]
        if ownership_callback is not None:
            split_roots = ownership_context_roots + (
                candidate,
                split_records,
            )
            split_roles = ownership_context_roles + (
                "exact_construction_candidate",
                "compression_ledger_in_progress",
            )
            _emit_ownership_event(
                ownership_callback,
                "sample",
                split_roots,
                scope="compression",
                checkpoint="pre_native_compression_split",
                root_roles=split_roles,
                construction_epoch=epoch,
                split_index=split_index,
            )
            del split_roots, split_roles
        with stage_span(f"native_compression_split:{split_index}"):
            if ownership_callback is None:
                record = _execute_compression_split(
                    candidate=candidate,
                    construction_row=construction_row,
                    split_index=split_index,
                    edge=edge,
                    options=options,
                    evidence=evidence,
                    gate_count=gate_count,
                    stage_span=stage_span,
                )
            else:
                record = _execute_compression_split(
                    candidate=candidate,
                    construction_row=construction_row,
                    split_index=split_index,
                    edge=edge,
                    options=options,
                    evidence=evidence,
                    gate_count=gate_count,
                    stage_span=stage_span,
                    ownership_callback=ownership_callback,
                    ownership_context_roots=ownership_context_roots,
                    ownership_context_roles=ownership_context_roles,
                    construction_epoch=epoch,
                    compression_ledger_in_progress=split_records,
                )
        split_records.append(record)
        if ownership_callback is not None:
            split_roots = ownership_context_roots + (
                candidate,
                split_records,
            )
            split_roles = ownership_context_roles + (
                "exact_construction_candidate",
                "compression_ledger_in_progress",
            )
            _emit_ownership_event(
                ownership_callback,
                "sample",
                split_roots,
                scope="compression",
                checkpoint="post_native_compression_split",
                root_roles=split_roles,
                construction_epoch=epoch,
                split_index=split_index,
            )
            del split_roots, split_roles
    if len(candidate._gates) != gate_count:
        raise ValueError(
            "raw identity compression changed physical gate history"
        )
    if options.max_bond is not None:
        for edge in candidate.edges:
            if int(candidate._psi.bond_size(*edge)) > options.max_bond:
                raise ValueError(
                    "compressed graph contains a bond above the cap"
                )
    _validate_compression_precision(candidate)
    candidate._backend_gate_cache = {}
    candidate._storage = {}
    candidate._sampled_conditionals = {}
    candidate._sample_n_gates = -1
    frozen_records = tuple(split_records)
    ledger = TreeCompressionLedger(
        compression_revision=_COMPRESSION_REVISION,
        construction_epoch_before=epoch,
        construction_epoch_after=epoch + 1,
        routed_edge_order=canonical_route,
        split_records=frozen_records,
        configured_max_bond=options.max_bond,
        configured_cutoff=options.cutoff,
        configured_cutoff_mode=options.cutoff_mode,
        configured_method=options.method,
        configured_renorm=options.renorm,
        configured_absorb=options.absorb,
        configured_smudge=options.smudge,
        configured_power=options.power,
        low_level_contract="reduce-split",
        shadow_evidence_enabled=evidence,
        positive_discarded_event_count=sum(
            row.positive_discarded_weight for row in frozen_records
        ),
        dimension_reduction_event_count=(
            sum(row.dimension_reduced for row in frozen_records)
            if evidence
            else None
        ),
        total_discarded_squared_weight_diagnostic_only=(
            math.fsum(row.discarded_squared_weight for row in frozen_records)
            if evidence
            else None
        ),
        any_smudge_actually_used=any(
            row.smudge_actually_used for row in frozen_records
        ),
        physical_gate_count_before=gate_count,
        physical_gate_count_after=len(candidate._gates),
    )
    return TreeCompressionExecutionResult(
        circuit=candidate,
        ledger=ledger,
    )


def execute_tree_identity_compression(
    circuit,
    *,
    construction_edge_bonds,
    routing_tree_edges,
    construction_epoch,
    shadow_evidence=False,
    routed_edge_order=None,
    span_factory=None,
) -> TreeCompressionExecutionResult:
    """Functionally compress an exact construction on a defensive copy."""

    return _execute_tree_identity_compression(
        circuit,
        construction_edge_bonds=construction_edge_bonds,
        routing_tree_edges=routing_tree_edges,
        construction_epoch=construction_epoch,
        shadow_evidence=shadow_evidence,
        routed_edge_order=routed_edge_order,
        copy_input=True,
        span_factory=span_factory,
    )


def _compress_owned_tree_candidate(
    circuit,
    *,
    construction_edge_bonds,
    routing_tree_edges,
    construction_epoch,
    shadow_evidence=False,
    span_factory=None,
    ownership_callback=None,
    ownership_context_roots=(),
    ownership_context_roles=(),
) -> TreeCompressionExecutionResult:
    """Compress an exclusively owned, uncommitted carrier candidate."""

    if ownership_callback is None:
        return _execute_tree_identity_compression(
            circuit,
            construction_edge_bonds=construction_edge_bonds,
            routing_tree_edges=routing_tree_edges,
            construction_epoch=construction_epoch,
            shadow_evidence=shadow_evidence,
            routed_edge_order=None,
            copy_input=False,
            span_factory=span_factory,
        )
    return _execute_tree_identity_compression(
        circuit,
        construction_edge_bonds=construction_edge_bonds,
        routing_tree_edges=routing_tree_edges,
        construction_epoch=construction_epoch,
        shadow_evidence=shadow_evidence,
        routed_edge_order=None,
        copy_input=False,
        span_factory=span_factory,
        ownership_callback=ownership_callback,
        ownership_context_roots=ownership_context_roots,
        ownership_context_roles=ownership_context_roles,
    )
