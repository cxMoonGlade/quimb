"""Quimb PEPS carrier seam for the experimental GCAPEPS adapter."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from ...tensor.circuit.gates import Gate
from ...tensor.circuit.peps import CircuitPEPSSimpleUpdate
from ._numerics import NUMERICAL_TOLERANCE, finite_float64_scalar
from .coherent import CoherentPauliSum
from .native import (
    NativePauliRotationPlan,
    NativeTruncationLedger,
    compile_native_pauli_rotation,
    execute_native_pauli_rotation,
)
from .pauli import (
    QubitPauliWord,
    local_pauli_rotation_matrix,
)
from .pepo import (
    EdgeBondUpdate,
    lower_pauli_sum_into_raw_peps,
    validate_lowering_against_peps,
    validate_numpy_complex128_peps,
)
from .resources import (
    GCAPEPSResourceLimits,
    PEPOConstructionLedger,
)


class CarrierStateError(RuntimeError):
    """Raised when a carrier update would produce invalid state data."""


class UnsupportedResidualOperation(CarrierStateError):
    """Raised when an operation needs an unimplemented lowerer."""


DENSE_OPERATOR_ACTION_MAX_QUBITS = 10
_DENSE_OPERATOR_ACTION_EPS_MULTIPLIER = 512


@dataclass(frozen=True)
class DenseOperatorActionEvidence:
    """Exact-small evidence for one operator action on the current state."""

    max_qubits: int
    qubit_count: int
    checked: bool
    status: str
    reference_method: str
    maximum_amplitude_error: float | None
    state_vector_l2_error: float | None
    coefficient_l1_norm: float | None
    maximum_amplitude_backward_scale: float | None
    state_vector_l2_backward_scale: float | None
    allowed_maximum_amplitude_error: float | None
    allowed_state_vector_l2_error: float | None
    tolerance_formula: str
    precision_dtype: str = "complex128"
    independence_class: str = "same_ir_not_an_independent_oracle"
    epistemic_class: str = "numerical_only_exact_small_state_action_check"


@dataclass(frozen=True)
class ResidualUpdate:
    """Value-level provenance for one residual carrier update."""

    operation: str
    strategy: str
    support: tuple[int, ...]
    sites: tuple[object, ...]
    max_bond_before: int
    max_bond_after: int
    max_bond_limit: int | None
    cutoff: float
    residual_revision_before: int = 0
    residual_revision_after: int = 0
    declared_term_count: int | None = None
    active_term_count: int | None = None
    dependence_set: tuple[int, ...] = ()
    routing_root: object | None = None
    routing_vertices: tuple[object, ...] = ()
    routing_tree_edges: tuple[tuple[object, object], ...] = ()
    edge_bonds: tuple[EdgeBondUpdate, ...] = ()
    gauge_strategy: str | None = None
    truncation_applied: bool | None = None
    candidate_norm_squared: float | None = None
    nonzero_validation: str | None = None
    contraction_optimize: object | None = None
    resource_ledger: PEPOConstructionLedger | None = None
    dense_operator_action: DenseOperatorActionEvidence | None = field(
        default=None,
        kw_only=True,
    )
    native_plan: NativePauliRotationPlan | None = field(
        default=None,
        kw_only=True,
    )
    native_truncation_ledger: NativeTruncationLedger | None = field(
        default=None,
        kw_only=True,
    )
    precision_dtype: str = "complex128"
    array_backend: str = "numpy"
    gauge_certification: str | None = None
    gauge_reconditioned: bool | None = None
    gauge_finite: bool | None = None
    gauge_conditioning_status: str | None = None
    compression_applied: bool | None = None
    smudging_applied: bool | None = None
    approximate_contraction_applied: bool | None = None


@dataclass(frozen=True)
class BranchEvidence:
    """Born and numerical provenance for one local measure-reset branch."""

    outcome: int
    probability: float
    probability_method: str
    parent_norm_squared: float
    raw_branch_norm_squared: float
    normalized_child_norm_squared: float
    contraction_optimize: object
    site: object
    max_bond: int
    max_bond_limit: int | None
    cutoff: float


@dataclass(frozen=True)
class MeasurementBranch:
    """One exact local computational-basis measure-reset branch."""

    outcome: int
    probability: float
    carrier: "QuimbPEPSCarrier | None"
    evidence: BranchEvidence | None


def _independent_circuit_copy(circuit: CircuitPEPSSimpleUpdate):
    """Copy mutable branch state, including gauges and conversion caches."""

    new = circuit.copy()
    new._psi = circuit._psi.copy(deep=True)
    new.gauges = {
        index: copy.deepcopy(value) for index, value in circuit.gauges.items()
    }
    new._backend_gate_cache = {}
    new._storage = {}
    new._sampled_conditionals = {}
    new._sample_n_gates = -1
    return new


def _finite_real_scalar(value, *, name: str) -> float:
    scalar = complex(value)
    if not math.isfinite(scalar.real) or not math.isfinite(scalar.imag):
        raise CarrierStateError(f"{name} is non-finite")
    scale = max(1.0, abs(scalar.real))
    if abs(scalar.imag) > NUMERICAL_TOLERANCE * scale:
        raise CarrierStateError(
            f"{name} has an unexpected imaginary residual {scalar.imag}"
        )
    return float(scalar.real)


def _dense_circuit_vector(*, circuit, sites, optimize) -> np.ndarray:
    psi = circuit.psi
    physical_inds = tuple(psi.site_ind(site) for site in sites)
    vector = np.asarray(
        psi.to_dense(
            physical_inds,
            to_qarray=False,
            to_ket=False,
            optimize=optimize,
        )
    ).reshape(-1)
    if vector.dtype != np.dtype(np.complex128):
        raise TypeError(
            "dense carrier vector dtype must be complex128, "
            f"got {vector.dtype}"
        )
    if vector.size != 1 << len(sites):
        raise CarrierStateError("dense carrier vector has the wrong width")
    if not np.isfinite(vector).all():
        raise CarrierStateError("dense carrier vector is non-finite")
    return vector.copy()


def _stable_l2_norm(vector: np.ndarray) -> float:
    scale = float(np.max(np.abs(vector)))
    if scale == 0.0:
        return 0.0
    normalized = vector / scale
    value = scale * float(np.sqrt(np.sum(np.abs(normalized) ** 2)))
    if not math.isfinite(value):
        raise CarrierStateError("dense operator-action error is non-finite")
    return value


def _dense_operator_action_evidence(
    *,
    circuit_after,
    operator: CoherentPauliSum,
    before_vector: np.ndarray | None,
    sites,
    optimize,
) -> DenseOperatorActionEvidence:
    qubit_count = len(sites)
    method = (
        "same_ir_dense_operator_matrix_times_pre_lowering_dense_peps_vector"
    )
    formula = (
        "max:512*eps*k*sum_abs_coeff*max_abs(before);"
        "l2:512*eps*k*sum_abs_coeff*l2(before);"
        "k=max(1,qubit_count,active_term_count)"
    )
    if qubit_count > DENSE_OPERATOR_ACTION_MAX_QUBITS:
        if before_vector is not None:
            raise CarrierStateError(
                "dense audit input exists above the exact-small ceiling"
            )
        return DenseOperatorActionEvidence(
            max_qubits=DENSE_OPERATOR_ACTION_MAX_QUBITS,
            qubit_count=qubit_count,
            checked=False,
            status="not_checked_above_exact_small_ceiling",
            reference_method=method,
            maximum_amplitude_error=None,
            state_vector_l2_error=None,
            coefficient_l1_norm=None,
            maximum_amplitude_backward_scale=None,
            state_vector_l2_backward_scale=None,
            allowed_maximum_amplitude_error=None,
            allowed_state_vector_l2_error=None,
            tolerance_formula=formula,
        )
    if before_vector is None:
        raise CarrierStateError(
            "dense audit input is missing below the ceiling"
        )
    canonical_terms = operator.require_nonzero()
    try:
        coefficient_l1_norm = math.fsum(
            abs(term.coefficient) for term in canonical_terms
        )
    except OverflowError as exc:
        raise CarrierStateError(
            "dense operator-action coefficient scale overflowed"
        ) from exc
    maximum_amplitude_backward_scale = coefficient_l1_norm * float(
        np.max(np.abs(before_vector))
    )
    state_vector_l2_backward_scale = coefficient_l1_norm * _stable_l2_norm(
        before_vector
    )
    if not math.isfinite(
        maximum_amplitude_backward_scale
    ) or not math.isfinite(state_vector_l2_backward_scale):
        raise CarrierStateError(
            "dense operator-action backward-error scale is non-finite"
        )
    dense_operator = operator.to_dense(
        max_qubits=DENSE_OPERATOR_ACTION_MAX_QUBITS
    )
    reference = dense_operator @ before_vector
    candidate = _dense_circuit_vector(
        circuit=circuit_after,
        sites=sites,
        optimize=optimize,
    )
    if reference.dtype != np.dtype(np.complex128):
        raise TypeError("dense operator reference dtype must be complex128")
    if not np.isfinite(reference).all():
        raise CarrierStateError("dense operator reference is non-finite")
    difference = candidate - reference
    maximum_error = float(np.max(np.abs(difference)))
    l2_error = _stable_l2_norm(difference)
    multiplier = _DENSE_OPERATOR_ACTION_EPS_MULTIPLIER * max(
        1,
        qubit_count,
        len(canonical_terms),
    )
    allowed_maximum_error = float(
        np.finfo(np.float64).eps
        * multiplier
        * maximum_amplitude_backward_scale
    )
    allowed_l2_error = float(
        np.finfo(np.float64).eps * multiplier * state_vector_l2_backward_scale
    )
    if maximum_error > allowed_maximum_error or l2_error > allowed_l2_error:
        raise CarrierStateError(
            "dense operator-action audit failed: "
            f"max_error={maximum_error}, allowed={allowed_maximum_error}, "
            f"l2_error={l2_error}, allowed_l2={allowed_l2_error}"
        )
    return DenseOperatorActionEvidence(
        max_qubits=DENSE_OPERATOR_ACTION_MAX_QUBITS,
        qubit_count=qubit_count,
        checked=True,
        status="passed_exact_small_dense_operator_action",
        reference_method=method,
        maximum_amplitude_error=maximum_error,
        state_vector_l2_error=l2_error,
        coefficient_l1_norm=coefficient_l1_norm,
        maximum_amplitude_backward_scale=(maximum_amplitude_backward_scale),
        state_vector_l2_backward_scale=state_vector_l2_backward_scale,
        allowed_maximum_amplitude_error=allowed_maximum_error,
        allowed_state_vector_l2_error=allowed_l2_error,
        tolerance_formula=formula,
    )


class QuimbPEPSCarrier:
    """Persistent PEPS residual backed by ``CircuitPEPSSimpleUpdate``.

    The carrier supports local dense rotations, generic exact tree-routed
    coherent Pauli sums, and exact-small local Z measure-reset branching.
    Tree lowering is untruncated and currently validated on NumPy arrays.

    Parameters
    ----------
    circuit : CircuitPEPSSimpleUpdate
        Existing persistent PEPS circuit state. A defensive branch copy is
        taken.
    site_order : sequence[hashable], optional
        Explicit qubit-index to Quimb-site map. It must contain every circuit
        site exactly once. The default is ``circuit.sites``.
    contraction_optimize : object, optional
        Full-overlap contraction optimizer used only by exact-small evidence.
    resource_limits : GCAPEPSResourceLimits, optional
        Exact-shape construction guards. Limits are numerical-only resource
        policy and do not certify state or Record accuracy.
    pauli_rotation_strategy : {"exact_tree", "native_simple_update"}, optional
        Multi-site Hermitian Pauli-rotation lowering. The exact tree-PEPO
        construction remains the default. Native simple update is opt-in and
        records local split diagnostics rather than a global error bound.
    """

    def __init__(
        self,
        circuit: CircuitPEPSSimpleUpdate,
        *,
        site_order=None,
        contraction_optimize="auto-hq",
        resource_limits=None,
        pauli_rotation_strategy="exact_tree",
    ):
        if not isinstance(circuit, CircuitPEPSSimpleUpdate):
            raise TypeError("circuit must be a CircuitPEPSSimpleUpdate")
        if resource_limits is None:
            resource_limits = GCAPEPSResourceLimits()
        elif not isinstance(resource_limits, GCAPEPSResourceLimits):
            raise TypeError(
                "resource_limits must be a GCAPEPSResourceLimits or None"
            )
        if pauli_rotation_strategy not in (
            "exact_tree",
            "native_simple_update",
        ):
            raise ValueError(
                "pauli_rotation_strategy must be 'exact_tree' or "
                "'native_simple_update'"
            )
        validate_numpy_complex128_peps(
            psi=circuit._psi,
            gauges=circuit.gauges,
        )
        if site_order is None:
            sites = tuple(circuit.sites)
        else:
            sites = tuple(site_order)
        if len(sites) != len(circuit.sites):
            raise ValueError("site_order must contain every circuit site")
        if len(set(sites)) != len(sites):
            raise ValueError("site_order must not contain duplicates")
        if set(sites) != set(circuit.sites):
            raise ValueError("site_order does not match the circuit sites")
        self._circuit = _independent_circuit_copy(circuit)
        self._sites = sites
        self._contraction_optimize = contraction_optimize
        self._resource_limits = resource_limits
        self._routed_rank_products = {tuple(edge): 1 for edge in circuit.edges}
        self._refactor_operator_schmidt_products = {
            tuple(edge): 1 for edge in circuit.edges
        }
        self._revision = 0
        self._pauli_rotation_strategy = pauli_rotation_strategy

    @classmethod
    def _from_owned(
        cls,
        circuit,
        *,
        sites,
        contraction_optimize,
        resource_limits,
        routed_rank_products,
        refactor_operator_schmidt_products,
        revision,
        pauli_rotation_strategy,
    ) -> "QuimbPEPSCarrier":
        out = object.__new__(cls)
        out._circuit = circuit
        out._sites = sites
        out._contraction_optimize = contraction_optimize
        out._resource_limits = resource_limits
        out._routed_rank_products = dict(routed_rank_products)
        out._refactor_operator_schmidt_products = dict(
            refactor_operator_schmidt_products
        )
        out._revision = revision
        out._pauli_rotation_strategy = pauli_rotation_strategy
        return out

    @property
    def num_qubits(self) -> int:
        """Number of computational qubits in the carrier."""

        return len(self._sites)

    @property
    def backend_name(self) -> str:
        """Carrier identity without claiming exact PEPS contraction."""

        return "quimb-circuit-peps-simple-update"

    @property
    def site_order(self) -> tuple[object, ...]:
        """Frozen qubit-index to PEPS-site mapping."""

        return self._sites

    @property
    def num_gates(self) -> int:
        """Number of gates absorbed by the residual PEPS circuit."""

        return self._circuit.num_gates

    @property
    def residual_revision(self) -> int:
        """Number of committed adapter-level residual mutations."""

        return self._revision

    @property
    def max_bond_dimension(self) -> int:
        """Current maximum PEPS virtual-bond dimension."""

        value = self._circuit._psi.max_bond()
        return 1 if value is None else int(value)

    @property
    def max_bond_limit(self) -> int | None:
        """Configured simple-update bond cap."""

        value = self._circuit.gate_opts.get("max_bond")
        return None if value is None else int(value)

    @property
    def cutoff(self) -> float:
        """Configured simple-update singular-value cutoff."""

        return float(self._circuit.gate_opts.get("cutoff", 0.0))

    @property
    def resource_limits(self) -> GCAPEPSResourceLimits:
        """Frozen numerical-only construction limits."""

        return self._resource_limits

    @property
    def pauli_rotation_strategy(self) -> str:
        """Frozen lowering strategy for multi-site Pauli rotations."""

        return self._pauli_rotation_strategy

    @property
    def routed_rank_products(
        self,
    ) -> tuple[tuple[tuple[object, object], int], ...]:
        """Per-edge PEPO-only products from Eq. (17)."""

        return tuple(self._routed_rank_products.items())

    @property
    def refactor_operator_schmidt_products(
        self,
    ) -> tuple[tuple[tuple[object, object], int], ...]:
        """Per-edge cumulative refactor products, currently all one."""

        return tuple(self._refactor_operator_schmidt_products.items())

    @property
    def total_bond_growth_products(
        self,
    ) -> tuple[tuple[tuple[object, object], int], ...]:
        """Per-edge PEPO times refactor construction factors."""

        refactor_by_edge = {
            frozenset(edge): value
            for edge, value in self._refactor_operator_schmidt_products.items()
        }
        return tuple(
            (
                edge,
                pepo_product * refactor_by_edge[frozenset(edge)],
            )
            for edge, pepo_product in self._routed_rank_products.items()
        )

    @property
    def circuit(self) -> CircuitPEPSSimpleUpdate:
        """Return an independent circuit snapshot."""

        self._validate_owned_precision()
        return _independent_circuit_copy(self._circuit)

    def _validate_owned_precision(self) -> None:
        """Fail closed if private carrier data left the c128 NumPy lane."""

        validate_numpy_complex128_peps(
            psi=self._circuit._psi,
            gauges=self._circuit.gauges,
        )

    def copy(self) -> "QuimbPEPSCarrier":
        """Return an independent branch carrier."""

        self._validate_owned_precision()
        return self._from_owned(
            _independent_circuit_copy(self._circuit),
            sites=self._sites,
            contraction_optimize=self._contraction_optimize,
            resource_limits=self._resource_limits,
            routed_rank_products=self._routed_rank_products,
            refactor_operator_schmidt_products=(
                self._refactor_operator_schmidt_products
            ),
            pauli_rotation_strategy=self._pauli_rotation_strategy,
            revision=self._revision,
        )

    def state_vector(self, *, max_qubits: int = 12) -> np.ndarray:
        """Exactly contract a small carrier into a dense audit vector."""

        self._validate_owned_precision()
        if isinstance(max_qubits, bool) or not isinstance(max_qubits, int):
            raise TypeError("max_qubits must be an integer")
        if self.num_qubits > max_qubits:
            raise CarrierStateError(
                f"dense audit guard {max_qubits} < {self.num_qubits}"
            )
        return _dense_circuit_vector(
            circuit=self._circuit,
            sites=self._sites,
            optimize=self._contraction_optimize,
        )

    def gauge_snapshot(self) -> dict[str, np.ndarray]:
        """Copy the current Vidal gauges for branch-isolation evidence."""

        self._validate_owned_precision()
        return {
            index: np.asarray(value).copy()
            for index, value in self._circuit.gauges.items()
        }

    def _require_word(self, word: QubitPauliWord) -> QubitPauliWord:
        if not isinstance(word, QubitPauliWord):
            raise TypeError("word must be a QubitPauliWord")
        if word.num_qubits != self.num_qubits:
            raise ValueError("Pauli width does not match carrier width")
        return word

    def apply_pauli_rotation(
        self,
        word: QubitPauliWord,
        angle_radians: float,
    ) -> ResidualUpdate:
        """Apply one coherent signed-Pauli rotation atomically.

        The identity and Pauli terms are materialized as one dense local
        operator. They are never applied sequentially or sampled as a twirl.
        """

        checked = self._require_word(word)
        self._validate_owned_precision()
        angle = finite_float64_scalar(
            angle_radians,
            name="angle_radians",
        )
        operator = CoherentPauliSum.pauli_rotation(checked, angle)
        support = checked.support
        before = self.max_bond_dimension
        revision_before = self._revision
        if not support:
            return ResidualUpdate(
                operation="pauli_rotation",
                strategy="global_phase_elided",
                support=(),
                sites=(),
                max_bond_before=before,
                max_bond_after=before,
                max_bond_limit=self.max_bond_limit,
                cutoff=self.cutoff,
                residual_revision_before=revision_before,
                residual_revision_after=revision_before,
                declared_term_count=operator.declared_term_count,
                active_term_count=operator.active_term_count,
                gauge_strategy="unchanged",
                truncation_applied=False,
                nonzero_validation="unitary_pauli_rotation",
                gauge_certification="unchanged_representation_only",
                gauge_reconditioned=False,
                gauge_finite=True,
                gauge_conditioning_status="not_evaluated",
                compression_applied=False,
                smudging_applied=False,
                approximate_contraction_applied=False,
            )
        if len(support) > 1:
            if self._pauli_rotation_strategy == "native_simple_update":
                return self._apply_native_pauli_rotation(
                    checked,
                    angle,
                    operator,
                )
            return self._apply_coherent_pauli_sum(
                operator,
                operation="pauli_rotation",
                nonzero_certificate="unitary_pauli_rotation",
            )
        sites = tuple(self._sites[qubit] for qubit in support)
        matrix = local_pauli_rotation_matrix(checked, angle)
        candidate = _independent_circuit_copy(self._circuit)
        candidate.apply_gates((Gate.from_raw(matrix, qubits=sites),))
        validate_numpy_complex128_peps(
            psi=candidate._psi,
            gauges=candidate.gauges,
        )
        self._circuit = candidate
        self._revision += 1
        return ResidualUpdate(
            operation="pauli_rotation",
            strategy="one_site_coherent_dense",
            support=support,
            sites=sites,
            max_bond_before=before,
            max_bond_after=self.max_bond_dimension,
            max_bond_limit=self.max_bond_limit,
            cutoff=self.cutoff,
            residual_revision_before=revision_before,
            residual_revision_after=self._revision,
            declared_term_count=operator.declared_term_count,
            active_term_count=operator.active_term_count,
            dependence_set=operator.dependence_set,
            gauge_strategy="unchanged",
            truncation_applied=False,
            nonzero_validation="unitary_pauli_rotation",
            gauge_certification="unchanged_representation_only",
            gauge_reconditioned=False,
            gauge_finite=True,
            gauge_conditioning_status="not_evaluated",
            compression_applied=False,
            smudging_applied=False,
            approximate_contraction_applied=False,
        )

    def _apply_native_pauli_rotation(
        self,
        word: QubitPauliWord,
        angle_radians: float,
        operator: CoherentPauliSum,
    ) -> ResidualUpdate:
        """Apply one graph-local native gadget on an owned candidate.

        Every two-site split is accompanied by an uncapped shadow replay.
        Its discarded-weight ledger is a local cause diagnostic, not a
        whole-state or Record error bound.
        """

        before = self.max_bond_dimension
        revision_before = self._revision
        plan = compile_native_pauli_rotation(
            word,
            angle_radians,
            site_order=self._sites,
            graph_edges=self._circuit.edges,
        )
        execution = execute_native_pauli_rotation(self._circuit, plan)
        candidate = execution.circuit
        ledger = execution.ledger
        validate_numpy_complex128_peps(
            psi=candidate._psi,
            gauges=candidate.gauges,
        )
        after_value = candidate._psi.max_bond()
        after = 1 if after_value is None else int(after_value)
        revision_after = revision_before + 1
        truncation_applied = ledger.positive_discarded_event_count > 0
        update = ResidualUpdate(
            operation="pauli_rotation",
            strategy="native_graph_local_pauli_rotation_simple_update",
            support=word.support,
            sites=plan.support_sites,
            max_bond_before=before,
            max_bond_after=after,
            max_bond_limit=self.max_bond_limit,
            cutoff=self.cutoff,
            residual_revision_before=revision_before,
            residual_revision_after=revision_after,
            declared_term_count=operator.declared_term_count,
            active_term_count=operator.active_term_count,
            dependence_set=operator.dependence_set,
            routing_root=plan.routing_root,
            routing_vertices=plan.routing_vertices,
            routing_tree_edges=plan.routing_tree_edges,
            edge_bonds=(),
            gauge_strategy="quimb_native_simple_update_per_two_site_split",
            truncation_applied=truncation_applied,
            candidate_norm_squared=None,
            nonzero_validation=(
                "unitary_target_with_local_truncation_diagnostic"
                if truncation_applied
                else "unitary_pauli_rotation"
            ),
            contraction_optimize=None,
            resource_ledger=None,
            dense_operator_action=None,
            native_plan=plan,
            native_truncation_ledger=ledger,
            gauge_certification=(
                "local_simple_update_spectrum_not_global_certificate"
            ),
            gauge_reconditioned=ledger.two_site_step_count > 0,
            gauge_finite=True,
            gauge_conditioning_status="local_simple_update_only",
            compression_applied=ledger.dimension_reduction_event_count > 0,
            smudging_applied=ledger.any_smudging_applied,
            approximate_contraction_applied=False,
        )
        self._circuit = candidate
        self._revision = revision_after
        return update

    def apply_coherent_pauli_sum(
        self,
        operator: CoherentPauliSum,
        *,
        operation: str = "coherent_pauli_sum",
    ) -> ResidualUpdate:
        """Apply one coherent Pauli sum by exact tree-routed PEPO lowering."""

        return self._apply_coherent_pauli_sum(
            operator,
            operation=operation,
            nonzero_certificate=None,
        )

    def _apply_coherent_pauli_sum(
        self,
        operator: CoherentPauliSum,
        *,
        operation: str,
        nonzero_certificate: str | None,
    ) -> ResidualUpdate:
        """Owned candidate implementation with an internal proof seam."""

        if not isinstance(operator, CoherentPauliSum):
            raise TypeError("operator must be a CoherentPauliSum")
        if operator.num_qubits != self.num_qubits:
            raise ValueError("operator width does not match carrier width")
        if not isinstance(operation, str) or not operation:
            raise ValueError("operation must be a nonempty string")

        before = self.max_bond_dimension
        revision_before = self._revision
        expected_routed_rank_products = dict(self._routed_rank_products)
        expected_refactor_products = dict(
            self._refactor_operator_schmidt_products
        )
        candidate = _independent_circuit_copy(self._circuit)
        dense_before_vector = (
            _dense_circuit_vector(
                circuit=candidate,
                sites=self._sites,
                optimize=self._contraction_optimize,
            )
            if self.num_qubits <= DENSE_OPERATOR_ACTION_MAX_QUBITS
            else None
        )
        expected_gauges_before = {
            index: value.copy() for index, value in candidate.gauges.items()
        }
        lowering = lower_pauli_sum_into_raw_peps(
            psi=candidate._psi,
            gauges=candidate.gauges,
            operator=operator,
            site_order=self._sites,
            graph_edges=candidate.edges,
            resource_limits=self._resource_limits,
            routed_rank_products=dict(expected_routed_rank_products),
            refactor_operator_schmidt_products=dict(
                expected_refactor_products
            ),
            convert_array=(
                candidate._maybe_convert if candidate.convert_eager else None
            ),
        )
        validate_lowering_against_peps(
            psi=candidate._psi,
            gauges=candidate.gauges,
            lowering=lowering,
            expected_operator=operator,
            expected_site_order=self._sites,
            expected_resource_limits=self._resource_limits,
            expected_routed_rank_products=expected_routed_rank_products,
            expected_gauges_before=expected_gauges_before,
            expected_refactor_operator_schmidt_products=(
                expected_refactor_products
            ),
        )
        dense_operator_action = _dense_operator_action_evidence(
            circuit_after=candidate,
            operator=operator,
            before_vector=dense_before_vector,
            sites=self._sites,
            optimize=self._contraction_optimize,
        )
        if nonzero_certificate is None:
            candidate_norm = _finite_real_scalar(
                candidate.psi.norm(
                    squared=True,
                    optimize=self._contraction_optimize,
                ),
                name="candidate norm",
            )
            if candidate_norm <= 0.0:
                raise CarrierStateError(
                    "coherent operator annihilates the carrier state"
                )
            nonzero_validation = "full_overlap_exact"
        else:
            candidate_norm = None
            nonzero_validation = nonzero_certificate
        candidate._backend_gate_cache = {}
        candidate._storage = {}
        candidate._sampled_conditionals = {}
        candidate._sample_n_gates = -1
        after_value = candidate._psi.max_bond()
        after = 1 if after_value is None else int(after_value)
        revision_after = revision_before + 1
        update = ResidualUpdate(
            operation=operation,
            strategy="exact_tree_routed_coherent_pepo",
            support=lowering.union_support,
            sites=tuple(
                self._sites[qubit] for qubit in lowering.union_support
            ),
            max_bond_before=before,
            max_bond_after=after,
            max_bond_limit=self.max_bond_limit,
            cutoff=self.cutoff,
            residual_revision_before=revision_before,
            residual_revision_after=revision_after,
            declared_term_count=lowering.declared_term_count,
            active_term_count=lowering.active_term_count,
            dependence_set=lowering.dependence_set,
            routing_root=lowering.tree.root,
            routing_vertices=lowering.tree.vertices,
            routing_tree_edges=lowering.tree.edges,
            edge_bonds=lowering.edge_bonds,
            gauge_strategy=lowering.gauge_strategy,
            truncation_applied=False,
            candidate_norm_squared=candidate_norm,
            nonzero_validation=nonzero_validation,
            contraction_optimize=(
                self._contraction_optimize
                if nonzero_certificate is None
                else None
            ),
            resource_ledger=lowering.resource_ledger,
            dense_operator_action=dense_operator_action,
            gauge_certification="representation_only",
            gauge_reconditioned=False,
            gauge_finite=True,
            gauge_conditioning_status="not_evaluated_representation_only",
            compression_applied=False,
            smudging_applied=False,
            approximate_contraction_applied=False,
        )
        self._circuit = candidate
        self._routed_rank_products = lowering.routed_rank_products_after
        self._refactor_operator_schmidt_products = (
            lowering.refactor_operator_schmidt_products_after
        )
        self._revision = revision_after
        return update

    def _exact_local_density_and_norm(
        self,
        qubit: int,
    ) -> tuple[np.ndarray, float]:
        site = self._sites[qubit]
        rho, norm = self._circuit.psi.partial_trace_exact(
            (site,),
            optimize=self._contraction_optimize,
            normalized="return",
            get="matrix",
        )
        matrix = np.asarray(rho).reshape(2, 2)
        if matrix.dtype != np.dtype(np.complex128):
            raise TypeError(
                "local reduced density dtype must be complex128, "
                f"got {matrix.dtype}"
            )
        if not np.isfinite(matrix).all():
            raise CarrierStateError(
                "local reduced density matrix is non-finite"
            )
        parent_norm = _finite_real_scalar(norm, name="parent norm")
        scale = max(1.0, parent_norm)
        hermitian_error = float(np.max(np.abs(matrix - matrix.conj().T)))
        if hermitian_error > NUMERICAL_TOLERANCE * scale:
            raise CarrierStateError(
                "local reduced density matrix is not Hermitian: "
                f"error={hermitian_error}"
            )
        trace = _finite_real_scalar(np.trace(matrix), name="local trace")
        if abs(trace - parent_norm) > NUMERICAL_TOLERANCE * scale:
            raise CarrierStateError(
                "local reduced density trace disagrees with parent norm"
            )
        return matrix, parent_norm

    def _measure_reset_z(
        self,
        qubit: int,
        outcome: int,
        raw_branch_norm: float,
        parent_norm: float,
    ) -> MeasurementBranch:
        if parent_norm <= 0.0:
            raise CarrierStateError("parent norm must be positive")
        if raw_branch_norm < 0.0:
            raise CarrierStateError("branch norm is negative")
        if raw_branch_norm > parent_norm:
            raise CarrierStateError("branch norm exceeds parent norm")
        probability = raw_branch_norm / parent_norm
        if raw_branch_norm == 0.0:
            return MeasurementBranch(
                outcome=outcome,
                probability=0.0,
                carrier=None,
                evidence=None,
            )

        reset_map = np.zeros((2, 2), dtype=np.complex128)
        reset_map[0, outcome] = 1.0 / math.sqrt(raw_branch_norm)
        candidate = _independent_circuit_copy(self._circuit)
        site = self._sites[qubit]
        candidate.apply_gates((Gate.from_raw(reset_map, qubits=(site,)),))
        validate_numpy_complex128_peps(
            psi=candidate._psi,
            gauges=candidate.gauges,
        )
        child_norm = _finite_real_scalar(
            candidate.psi.norm(
                squared=True,
                optimize=self._contraction_optimize,
            ),
            name="normalized child norm",
        )
        allowed = max(100.0 * NUMERICAL_TOLERANCE, 1e-10)
        if abs(child_norm - 1.0) > allowed:
            raise CarrierStateError(
                "exact-small reset branch failed normalization: "
                f"norm^2={child_norm}"
            )
        child = self._from_owned(
            candidate,
            sites=self._sites,
            contraction_optimize=self._contraction_optimize,
            resource_limits=self._resource_limits,
            routed_rank_products=self._routed_rank_products,
            refactor_operator_schmidt_products=(
                self._refactor_operator_schmidt_products
            ),
            pauli_rotation_strategy=self._pauli_rotation_strategy,
            revision=self._revision + 1,
        )
        evidence = BranchEvidence(
            outcome=outcome,
            probability=probability,
            probability_method="full_overlap_exact",
            parent_norm_squared=parent_norm,
            raw_branch_norm_squared=raw_branch_norm,
            normalized_child_norm_squared=child_norm,
            contraction_optimize=self._contraction_optimize,
            site=site,
            max_bond=child.max_bond_dimension,
            max_bond_limit=child.max_bond_limit,
            cutoff=child.cutoff,
        )
        return MeasurementBranch(
            outcome=outcome,
            probability=probability,
            carrier=child,
            evidence=evidence,
        )

    def fork_measure_reset_z(
        self,
        qubit: int,
    ) -> tuple[MeasurementBranch, MeasurementBranch]:
        """Fork exact local ``Z`` measurement and reset both outcomes to zero.

        The parent is immutable. For outcome ``b`` the child receives
        ``|0><b| / sqrt(<psi| |b><b| |psi>)`` as one raw local map.
        Positive probabilities are never floored to zero.
        """

        if isinstance(qubit, bool) or not isinstance(qubit, int):
            raise TypeError("qubit must be an integer")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError("qubit is outside the carrier")
        self._validate_owned_precision()
        density, parent_norm = self._exact_local_density_and_norm(qubit)
        masses = (
            _finite_real_scalar(density[0, 0], name="outcome-0 mass"),
            _finite_real_scalar(density[1, 1], name="outcome-1 mass"),
        )
        return (
            self._measure_reset_z(qubit, 0, masses[0], parent_norm),
            self._measure_reset_z(qubit, 1, masses[1], parent_norm),
        )
