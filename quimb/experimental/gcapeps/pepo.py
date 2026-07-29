"""Exact tree-routed coherent Pauli-sum lowering into a Quimb PEPS."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from ...tensor.tensor_core import (
    Tensor,
    rand_uuid,
    tensor_contract,
    tensor_multifuse,
)
from .coherent import CoherentPauliSum
from .pauli import PAULI_MATRICES
from .resources import (
    COMPLEX128_BYTES_PER_ELEMENT,
    DEFAULT_MAX_LOCAL_OPERATOR_ELEMENTS,
    GCAPEPSResourceLimits,
    PEPOConstructionLedger,
    PEPOResourceError,
    SiteTensorUpdate,
)
from .routing import RoutedTree, deterministic_routing_tree

_COMPLEX128 = np.dtype(np.complex128)
_ALLOWED_GAUGE_DTYPES = frozenset(
    (np.dtype(np.float64), np.dtype(np.complex128))
)
_PREFLIGHT_STAGE = "tree_pepo_construction_preflight"


@dataclass(frozen=True)
class EdgeBondUpdate:
    """Frozen per-edge construction evidence for one PEPO-on-PEPS update."""

    site_edge: tuple[object, object]
    qubit_edge: tuple[int, int]
    bond_index: str
    routed: bool
    state_bond_before: int
    operator_bond: int
    construction_bound: int
    predicted_state_bond_after: int
    state_bond_after: int
    routed_rank_product_before: int
    routed_rank_product_after: int
    compressed: bool
    gauge_present_before: bool
    gauge_size_before: int | None
    gauge_size_after: int | None
    pepo_rank_factor: int = field(default=1, kw_only=True)
    refactor_operator_schmidt_factor: int = field(
        default=1,
        kw_only=True,
    )
    refactor_operator_schmidt_product_before: int = field(
        default=1,
        kw_only=True,
    )
    refactor_operator_schmidt_product_after: int = field(
        default=1,
        kw_only=True,
    )
    total_bond_growth_product_before: int = field(
        default=1,
        kw_only=True,
    )
    total_bond_growth_product_after: int = field(
        default=1,
        kw_only=True,
    )


@dataclass(frozen=True)
class TreePEPOLowering:
    """The routing choice and measured bond ledger after exact lowering."""

    tree: RoutedTree
    declared_term_count: int
    active_term_count: int
    union_support: tuple[int, ...]
    dependence_set: tuple[int, ...]
    edge_bonds: tuple[EdgeBondUpdate, ...]
    gauge_strategy: str
    max_local_operator_elements: int | None
    resource_ledger: PEPOConstructionLedger

    @property
    def routed_rank_products_after(
        self,
    ) -> dict[tuple[object, object], int]:
        """Per-edge routed-rank products after this construction."""

        return {
            row.site_edge: row.routed_rank_product_after
            for row in self.edge_bonds
        }

    @property
    def refactor_operator_schmidt_products_after(
        self,
    ) -> dict[tuple[object, object], int]:
        """Per-edge refactor products after this construction."""

        return {
            row.site_edge: row.refactor_operator_schmidt_product_after
            for row in self.edge_bonds
        }

    @property
    def total_bond_growth_products_after(
        self,
    ) -> dict[tuple[object, object], int]:
        """Per-edge combined PEPO and refactor products."""

        return {
            row.site_edge: row.total_bond_growth_product_after
            for row in self.edge_bonds
        }


@dataclass(frozen=True)
class _SiteConstructionPlan:
    site: object
    qubit: int
    routed_tree_degree: int
    operator_elements: int
    state_elements_before: int
    predicted_state_elements_after: int


def _edge_key(left, right):
    return frozenset((left, right))


def _require_numpy_complex128_array(array, *, name: str) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if array.dtype != _COMPLEX128:
        raise TypeError(f"{name} dtype must be complex128, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains a non-finite value")
    return array


def _require_numpy_complex128_tensor(tensor, *, name: str) -> np.ndarray:
    if tensor.backend != "numpy":
        raise TypeError(f"{name} backend must be numpy, got {tensor.backend}")
    return _require_numpy_complex128_array(tensor.data, name=name)


def _require_numpy_gauge(gauge, *, name: str) -> np.ndarray:
    if not isinstance(gauge, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if gauge.dtype not in _ALLOWED_GAUGE_DTYPES:
        raise TypeError(
            f"{name} dtype must be float64 or complex128, got {gauge.dtype}"
        )
    if not np.isfinite(gauge).all():
        raise ValueError(f"{name} contains a non-finite value")
    return gauge


def _validate_gauges_for_peps(*, psi, gauges) -> None:
    inner_indices = set(psi.inner_inds())
    for index, gauge in gauges.items():
        if index not in inner_indices:
            raise ValueError("gauge key is not an inner PEPS bond")
        array = _require_numpy_gauge(
            gauge,
            name=f"PEPS gauge {index}",
        )
        if array.size != int(psi.ind_size(index)):
            raise ValueError("PEPS gauge dimension disagrees with its bond")


def _resolve_resource_limits(
    *,
    resource_limits,
    max_local_operator_elements,
) -> GCAPEPSResourceLimits:
    if resource_limits is None:
        return GCAPEPSResourceLimits(
            max_local_operator_elements=max_local_operator_elements,
        )
    if not isinstance(resource_limits, GCAPEPSResourceLimits):
        raise TypeError(
            "resource_limits must be a GCAPEPSResourceLimits or None"
        )
    if max_local_operator_elements != DEFAULT_MAX_LOCAL_OPERATOR_ELEMENTS:
        return replace(
            resource_limits,
            max_local_operator_elements=max_local_operator_elements,
        )
    return resource_limits


def _enforce_resource_guard(
    *,
    metric: str,
    predicted: int,
    limit: int | None,
    detail: str,
    stage: str = _PREFLIGHT_STAGE,
) -> None:
    if limit is not None and predicted > limit:
        raise PEPOResourceError(
            stage=stage,
            metric=metric,
            predicted=predicted,
            limit=limit,
            detail=detail,
        )


def _require_positive_integer(value, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _normalize_edge_products(
    *,
    products,
    graph_edges,
    name: str,
) -> dict[frozenset, int]:
    graph_keys = {_edge_key(*edge) for edge in graph_edges}
    if products is None:
        return {key: 1 for key in graph_keys}
    if not isinstance(products, Mapping):
        raise TypeError(f"{name} must be a mapping or None")

    normalized = {}
    for raw_edge, value in products.items():
        if not isinstance(raw_edge, (tuple, list, frozenset)):
            raise TypeError(f"{name} keys must be two-site edges")
        edge = tuple(raw_edge)
        if len(edge) != 2:
            raise ValueError(f"{name} keys must contain two sites")
        key = _edge_key(*edge)
        if key in normalized:
            raise ValueError(f"{name} contains a duplicate edge")
        normalized[key] = _require_positive_integer(
            value,
            name=f"{name} value",
        )
    if set(normalized) != graph_keys:
        raise ValueError(f"{name} must cover exactly the PEPS graph")
    return normalized


def _normalize_routed_rank_products(
    *,
    routed_rank_products,
    graph_edges,
) -> dict[frozenset, int]:
    return _normalize_edge_products(
        products=routed_rank_products,
        graph_edges=graph_edges,
        name="routed_rank_products",
    )


def _normalize_refactor_operator_schmidt_products(
    *,
    refactor_operator_schmidt_products,
    graph_edges,
) -> dict[frozenset, int]:
    return _normalize_edge_products(
        products=refactor_operator_schmidt_products,
        graph_edges=graph_edges,
        name="refactor_operator_schmidt_products",
    )


def _finite_tensor_data(psi) -> None:
    for tensor in psi:
        _require_numpy_complex128_tensor(
            tensor,
            name="tree PEPO candidate tensor",
        )


def validate_numpy_complex128_peps(*, psi, gauges) -> None:
    """Validate the exact NumPy carrier precision without casting data."""

    _finite_tensor_data(psi)
    _validate_gauges_for_peps(psi=psi, gauges=gauges)


def validate_lowering_against_peps(
    *,
    psi,
    gauges,
    lowering: TreePEPOLowering,
    expected_operator: CoherentPauliSum,
    expected_site_order,
    expected_resource_limits: GCAPEPSResourceLimits,
    expected_routed_rank_products,
    expected_gauges_before,
    expected_refactor_operator_schmidt_products,
) -> None:
    """Recheck a frozen ledger against candidate and caller-owned policy."""

    if not isinstance(lowering, TreePEPOLowering):
        raise TypeError("lowering must be a TreePEPOLowering")
    if not isinstance(expected_operator, CoherentPauliSum):
        raise TypeError("expected_operator must be a CoherentPauliSum")
    if not isinstance(expected_resource_limits, GCAPEPSResourceLimits):
        raise TypeError(
            "expected_resource_limits must be a GCAPEPSResourceLimits"
        )
    if not isinstance(expected_gauges_before, Mapping):
        raise TypeError("expected_gauges_before must be a mapping")
    actual_graph_edges = tuple(psi.gen_bond_coos())
    expected_sites = tuple(expected_site_order)
    if len(expected_sites) != len(set(expected_sites)):
        raise ValueError("expected_site_order must contain unique sites")
    if set(expected_sites) != set(psi.sites):
        raise ValueError("expected_site_order does not match the PEPS")
    if expected_operator.num_qubits != len(expected_sites):
        raise ValueError("expected operator width does not match site order")
    expected_terms = expected_operator.require_nonzero()
    expected_active_count = len(expected_terms)
    if lowering.declared_term_count != expected_operator.declared_term_count:
        raise ValueError("declared term count disagrees with caller operator")
    if lowering.active_term_count != expected_active_count:
        raise ValueError("active term count disagrees with caller operator")
    if lowering.union_support != expected_operator.union_support:
        raise ValueError("union support disagrees with caller operator")
    if lowering.dependence_set != expected_operator.dependence_set:
        raise ValueError("dependence set disagrees with caller operator")
    expected_terminals = tuple(
        expected_sites[qubit] for qubit in expected_operator.dependence_set
    )
    expected_tree = deterministic_routing_tree(
        sites=expected_sites,
        graph_edges=actual_graph_edges,
        terminals=expected_terminals,
    )
    if lowering.tree != expected_tree:
        raise ValueError(
            "routing tree disagrees with caller operator and graph"
        )
    if lowering.gauge_strategy != ("extend_raw_vidal_gauge_over_term_label"):
        raise ValueError("unexpected exact tree gauge strategy")
    if lowering.max_local_operator_elements != (
        expected_resource_limits.max_local_operator_elements
    ):
        raise ValueError("lowering local operator limit disagrees with policy")
    expected_prior_products = _normalize_routed_rank_products(
        routed_rank_products=expected_routed_rank_products,
        graph_edges=actual_graph_edges,
    )
    expected_refactor_products = _normalize_refactor_operator_schmidt_products(
        refactor_operator_schmidt_products=(
            expected_refactor_operator_schmidt_products
        ),
        graph_edges=actual_graph_edges,
    )
    if set(expected_gauges_before) != set(gauges):
        raise ValueError("gauge keys changed during exact tree lowering")
    checked_gauges_before = {
        index: _require_numpy_gauge(
            gauge,
            name=f"input PEPS gauge {index}",
        )
        for index, gauge in expected_gauges_before.items()
    }
    ledger_keys = {_edge_key(*row.site_edge) for row in lowering.edge_bonds}
    actual_keys = {_edge_key(*edge) for edge in psi.gen_bond_coos()}
    if ledger_keys != actual_keys:
        raise ValueError("edge bond ledger does not match the PEPS graph")
    if len(ledger_keys) != len(lowering.edge_bonds):
        raise ValueError("edge bond ledger contains duplicate site edges")

    validate_numpy_complex128_peps(psi=psi, gauges=gauges)

    ledger = lowering.resource_ledger
    if not isinstance(ledger, PEPOConstructionLedger):
        raise TypeError("resource_ledger must be a PEPOConstructionLedger")
    if ledger.limits != expected_resource_limits:
        raise ValueError("resource ledger limits disagree with caller policy")
    site_rows = {row.site: row for row in ledger.site_tensors}
    if len(site_rows) != len(ledger.site_tensors):
        raise ValueError("site tensor ledger contains duplicate sites")
    if set(site_rows) != set(psi.sites):
        raise ValueError("site tensor ledger does not cover the PEPS")
    if {row.qubit for row in ledger.site_tensors} != set(
        range(len(ledger.site_tensors))
    ):
        raise ValueError("site tensor ledger qubits are not a permutation")
    for qubit, site in enumerate(expected_sites):
        if site_rows[site].qubit != qubit:
            raise ValueError("site tensor ledger disagrees with site order")
    peps_sites = set(psi.sites)
    tree_vertices = tuple(lowering.tree.vertices)
    if len(set(tree_vertices)) != len(tree_vertices):
        raise ValueError("routing tree contains duplicate vertices")
    if lowering.tree.root not in peps_sites:
        raise ValueError("routing tree root is not a PEPS site")
    if not set(lowering.tree.terminals).issubset(tree_vertices):
        raise ValueError("routing tree terminal is not a tree vertex")
    tree_degrees = {site: 0 for site in psi.sites}
    tree_adjacency = {site: set() for site in tree_vertices}
    tree_edge_keys = set()
    for edge in lowering.tree.edges:
        if len(edge) != 2 or edge[0] == edge[1]:
            raise ValueError("routing tree edge must join two distinct sites")
        key = _edge_key(*edge)
        if key in tree_edge_keys:
            raise ValueError("routing tree contains a duplicate edge")
        tree_edge_keys.add(key)
        for site in edge:
            if site not in tree_degrees:
                raise ValueError("routing tree contains a non-PEPS site")
            tree_degrees[site] += 1
            if site not in tree_adjacency:
                raise ValueError("routing tree edge endpoint is not a vertex")
        tree_adjacency[edge[0]].add(edge[1])
        tree_adjacency[edge[1]].add(edge[0])
    if not tree_edge_keys.issubset(actual_keys):
        raise ValueError("routing tree contains a non-PEPS edge")
    expected_vertices = {lowering.tree.root}
    for edge in lowering.tree.edges:
        expected_vertices.update(edge)
    if set(tree_vertices) != expected_vertices:
        raise ValueError("routing tree vertex ledger disagrees with its edges")
    visited = set()
    frontier = [lowering.tree.root]
    while frontier:
        site = frontier.pop()
        if site in visited:
            continue
        visited.add(site)
        frontier.extend(tree_adjacency[site] - visited)
    if (
        visited != set(tree_vertices)
        or len(tree_edge_keys) != len(visited) - 1
    ):
        raise ValueError("routing tree must be connected and acyclic")
    for site, row in site_rows.items():
        tensor = psi[site]
        data = _require_numpy_complex128_tensor(
            tensor,
            name=f"PEPS site {site}",
        )
        actual = int(data.size)
        if actual != row.state_elements_after:
            raise ValueError(
                "candidate PEPS disagrees with frozen bond ledger "
                "and site tensor ledger"
            )
        if actual != row.predicted_state_elements_after:
            raise ValueError(
                "candidate PEPS violates predicted site tensor size"
            )
        expected_degree = tree_degrees[site]
        if row.routed_tree_degree != expected_degree:
            raise ValueError("site tensor ledger route degree is inconsistent")
        expected_operator_elements = (
            4 * lowering.active_term_count**expected_degree
        )
        if row.operator_elements != expected_operator_elements:
            raise ValueError("site operator element ledger is inconsistent")
        expected_state_elements = (
            row.state_elements_before
            * lowering.active_term_count**expected_degree
        )
        if row.predicted_state_elements_after != expected_state_elements:
            raise ValueError("predicted site tensor growth is inconsistent")
        if row.operator_payload_bytes != (
            row.operator_elements * COMPLEX128_BYTES_PER_ELEMENT
        ):
            raise ValueError("operator payload byte ledger is inconsistent")
        if row.state_payload_bytes_before != (
            row.state_elements_before * COMPLEX128_BYTES_PER_ELEMENT
        ):
            raise ValueError("input state payload byte ledger is inconsistent")
        if row.predicted_state_payload_bytes_after != (
            row.predicted_state_elements_after * COMPLEX128_BYTES_PER_ELEMENT
        ):
            raise ValueError(
                "predicted state payload byte ledger is inconsistent"
            )
        if row.state_payload_bytes_after != (
            actual * COMPLEX128_BYTES_PER_ELEMENT
        ):
            raise ValueError(
                "output state payload byte ledger is inconsistent"
            )
        if row.state_backend_after != "numpy":
            raise ValueError("site tensor backend ledger is inconsistent")
        if row.state_dtype_after != "complex128":
            raise ValueError("site tensor dtype ledger is inconsistent")
        if row.state_backend_before != "numpy":
            raise ValueError(
                "input site tensor backend ledger is inconsistent"
            )
        if row.state_dtype_before != "complex128":
            raise ValueError("input site tensor dtype ledger is inconsistent")
    rebuilt_ledger = PEPOConstructionLedger.from_site_tensors(
        limits=ledger.limits,
        site_tensors=ledger.site_tensors,
    )
    if rebuilt_ledger != ledger:
        raise ValueError("aggregate construction resource ledger is invalid")
    validation_stage = "tree_pepo_construction_validation"
    _enforce_resource_guard(
        metric="max_local_operator_elements",
        predicted=ledger.operator_elements_largest_site,
        limit=expected_resource_limits.max_local_operator_elements,
        detail="completed local operator tensor exceeds resource guard",
        stage=validation_stage,
    )
    _enforce_resource_guard(
        metric="max_total_operator_elements",
        predicted=ledger.operator_elements_total,
        limit=expected_resource_limits.max_total_operator_elements,
        detail="completed operator tensors exceed resource guard",
        stage=validation_stage,
    )
    _enforce_resource_guard(
        metric="max_local_candidate_tensor_elements",
        predicted=ledger.predicted_state_elements_after_largest_site,
        limit=expected_resource_limits.max_local_candidate_tensor_elements,
        detail="completed local PEPS tensor exceeds resource guard",
        stage=validation_stage,
    )
    _enforce_resource_guard(
        metric="max_total_candidate_tensor_elements",
        predicted=ledger.predicted_state_elements_after_total,
        limit=expected_resource_limits.max_total_candidate_tensor_elements,
        detail="completed PEPS tensors exceed resource guard",
        stage=validation_stage,
    )

    site_to_qubit = {row.site: row.qubit for row in ledger.site_tensors}
    for row in lowering.edge_bonds:
        key = _edge_key(*row.site_edge)
        expected_routed = key in tree_edge_keys
        if row.routed != expected_routed:
            raise ValueError("edge routing ledger disagrees with routing tree")
        expected_qubit_edge = tuple(
            site_to_qubit[site] for site in row.site_edge
        )
        if row.qubit_edge != expected_qubit_edge:
            raise ValueError("edge qubit ledger disagrees with site ledger")
        bond = psi.bond(*row.site_edge)
        if bond != row.bond_index:
            raise ValueError("routed PEPS bond index changed after lowering")
        after = int(psi.bond_size(*row.site_edge))
        if after != row.state_bond_after:
            raise ValueError(
                "candidate PEPS disagrees with frozen bond ledger"
            )
        if after != row.predicted_state_bond_after:
            raise ValueError("candidate PEPS violates predicted bond size")
        if row.construction_bound != row.predicted_state_bond_after:
            raise ValueError("candidate PEPS violates tree construction bound")
        expected_state_bond = row.state_bond_before * row.operator_bond
        if row.predicted_state_bond_after != expected_state_bond:
            raise ValueError("predicted PEPS bond growth is inconsistent")
        expected_operator_bond = (
            lowering.active_term_count if row.routed else 1
        )
        if row.operator_bond != expected_operator_bond:
            raise ValueError("operator bond ledger disagrees with routed tree")
        _enforce_resource_guard(
            metric="max_predicted_bond_dimension",
            predicted=row.predicted_state_bond_after,
            limit=expected_resource_limits.max_predicted_bond_dimension,
            detail="completed PEPS bond exceeds resource guard",
            stage=validation_stage,
        )
        pepo_factor = _require_positive_integer(
            row.pepo_rank_factor,
            name="PEPO rank factor",
        )
        if pepo_factor != expected_operator_bond:
            raise ValueError("PEPO rank factor disagrees with routed tree")
        refactor_factor = _require_positive_integer(
            row.refactor_operator_schmidt_factor,
            name="refactor operator-Schmidt factor",
        )
        if refactor_factor != 1:
            raise ValueError(
                "tree PEPO lowering cannot report a nonidentity refactor"
            )
        expected_prior = expected_prior_products[key]
        pepo_before = _require_positive_integer(
            row.routed_rank_product_before,
            name="PEPO rank product before",
        )
        if pepo_before != expected_prior:
            raise ValueError(
                "routed-rank product ledger disagrees with caller prior"
            )
        pepo_after = _require_positive_integer(
            row.routed_rank_product_after,
            name="PEPO rank product after",
        )
        if pepo_after != pepo_before * pepo_factor:
            raise ValueError("routed-rank product ledger is inconsistent")
        expected_refactor_prior = expected_refactor_products[key]
        refactor_before = _require_positive_integer(
            row.refactor_operator_schmidt_product_before,
            name="refactor operator-Schmidt product before",
        )
        if refactor_before != expected_refactor_prior:
            raise ValueError(
                "refactor product ledger disagrees with caller prior"
            )
        refactor_after = _require_positive_integer(
            row.refactor_operator_schmidt_product_after,
            name="refactor operator-Schmidt product after",
        )
        if refactor_after != refactor_before * refactor_factor:
            raise ValueError("refactor product ledger is inconsistent")
        total_before = _require_positive_integer(
            row.total_bond_growth_product_before,
            name="total bond-growth product before",
        )
        if total_before != pepo_before * refactor_before:
            raise ValueError("total bond-growth prior is inconsistent")
        total_after = _require_positive_integer(
            row.total_bond_growth_product_after,
            name="total bond-growth product after",
        )
        if total_after != total_before * pepo_factor * refactor_factor:
            raise ValueError("total bond-growth product is inconsistent")
        if total_after != pepo_after * refactor_after:
            raise ValueError("split and total bond-growth ledgers disagree")
        _enforce_resource_guard(
            metric="max_routed_rank_product",
            predicted=pepo_after,
            limit=expected_resource_limits.max_routed_rank_product,
            detail="completed routed-rank product exceeds resource guard",
            stage=validation_stage,
        )
        _enforce_resource_guard(
            metric="max_total_bond_growth_product",
            predicted=total_after,
            limit=expected_resource_limits.max_total_bond_growth_product,
            detail="completed total bond-growth product exceeds resource guard",
            stage=validation_stage,
        )
        actual_gauge = gauges.get(bond)
        expected_gauge_before = checked_gauges_before.get(bond)
        actual_gauge_present = actual_gauge is not None
        if row.gauge_present_before != (expected_gauge_before is not None):
            raise ValueError("gauge-presence ledger is inconsistent")
        if actual_gauge_present != (expected_gauge_before is not None):
            raise ValueError("gauge presence changed during exact lowering")
        if actual_gauge_present:
            actual_gauge_size = int(actual_gauge.size)
            if row.gauge_size_before != int(expected_gauge_before.size):
                raise ValueError("input gauge-size ledger is inconsistent")
            if row.gauge_size_after != actual_gauge_size:
                raise ValueError("output gauge-size ledger is inconsistent")
            expected_gauge_after = (
                np.kron(
                    expected_gauge_before,
                    np.ones(
                        row.operator_bond,
                        dtype=expected_gauge_before.dtype,
                    ),
                )
                if row.routed
                else expected_gauge_before
            )
            if not np.array_equal(actual_gauge, expected_gauge_after):
                raise ValueError("gauge values violate exact lowering rule")
        elif (
            row.gauge_size_before is not None
            or row.gauge_size_after is not None
        ):
            raise ValueError("absent gauge must have absent size metadata")
        if row.compressed:
            raise ValueError("exact tree lowering cannot report compression")
    _finite_tensor_data(psi)


def _local_pepo_block(
    *,
    canonical_terms,
    qubit,
    incident_count,
    is_root,
) -> np.ndarray:
    rank = len(canonical_terms)
    shape = (2, 2) + (rank,) * incident_count
    block = np.zeros(shape, dtype=np.complex128)
    for alpha, term in enumerate(canonical_terms):
        scale = term.coefficient if is_root else 1.0 + 0.0j
        matrix = PAULI_MATRICES[term.word.codes[qubit]]
        if incident_count:
            selector = (slice(None), slice(None)) + (alpha,) * incident_count
            block[selector] += scale * matrix
        else:
            block += scale * matrix
    return block


def plan_pauli_sum_routing(
    *,
    operator: CoherentPauliSum,
    site_order,
    graph_edges,
) -> RoutedTree:
    """Plan the deterministic route once, before exact PEPO lowering."""

    if not isinstance(operator, CoherentPauliSum):
        raise TypeError("operator must be a CoherentPauliSum")
    sites = tuple(site_order)
    if operator.num_qubits != len(sites):
        raise ValueError("operator width does not match site_order")
    dependence_sites = tuple(
        sites[qubit] for qubit in operator.dependence_set
    )
    return deterministic_routing_tree(
        sites=sites,
        graph_edges=tuple(tuple(edge) for edge in graph_edges),
        terminals=dependence_sites,
    )


def _validate_precomputed_routing_tree(
    *,
    tree,
    sites,
    graph_edges,
    dependence_sites,
) -> RoutedTree:
    """Validate a trusted plan structurally without planning it again."""

    if not isinstance(tree, RoutedTree):
        raise TypeError("routing_tree must be a RoutedTree or None")
    rank = {site: index for index, site in enumerate(sites)}
    expected_terminals = tuple(
        sorted(set(dependence_sites), key=rank.__getitem__)
    )
    expected_root = expected_terminals[0] if expected_terminals else sites[0]
    if tree.terminals != expected_terminals:
        raise ValueError("routing tree terminals disagree with the operator")
    if tree.root != expected_root:
        raise ValueError("routing tree root disagrees with the site order")
    if len(tree.vertices) != len(set(tree.vertices)):
        raise ValueError("routing tree contains duplicate vertices")
    if any(site not in rank for site in tree.vertices):
        raise ValueError("routing tree contains a non-PEPS vertex")
    if tree.root not in tree.vertices:
        raise ValueError("routing tree vertices omit the root")
    if not set(tree.terminals).issubset(tree.vertices):
        raise ValueError("routing tree vertices omit a terminal")
    graph_keys = {_edge_key(*edge) for edge in graph_edges}
    tree_keys = set()
    adjacency = {site: set() for site in tree.vertices}
    for edge in tree.edges:
        if len(edge) != 2 or edge[0] == edge[1]:
            raise ValueError("routing tree edge is invalid")
        left, right = edge
        if left not in adjacency or right not in adjacency:
            raise ValueError("routing edge endpoint is not a tree vertex")
        if rank[left] >= rank[right]:
            raise ValueError("routing edge does not follow site order")
        key = _edge_key(left, right)
        if key in tree_keys:
            raise ValueError("routing tree contains a duplicate edge")
        if key not in graph_keys:
            raise ValueError("routing tree contains a non-PEPS edge")
        tree_keys.add(key)
        adjacency[left].add(right)
        adjacency[right].add(left)
    visited = set()
    frontier = [tree.root]
    while frontier:
        site = frontier.pop()
        if site in visited:
            continue
        visited.add(site)
        frontier.extend(adjacency[site] - visited)
    if visited != set(tree.vertices) or len(tree.edges) != len(visited) - 1:
        raise ValueError("routing tree must be connected and acyclic")
    expected_vertices = tuple(sorted(tree.vertices, key=rank.__getitem__))
    if tree.vertices != expected_vertices:
        raise ValueError("routing tree vertices do not follow site order")
    expected_edges = tuple(
        sorted(tree.edges, key=lambda edge: (rank[edge[0]], rank[edge[1]]))
    )
    if tree.edges != expected_edges:
        raise ValueError("routing tree edges do not follow site order")
    return tree


def lower_pauli_sum_into_raw_peps(
    *,
    psi,
    gauges,
    operator: CoherentPauliSum,
    site_order,
    graph_edges,
    convert_array=None,
    max_local_operator_elements=DEFAULT_MAX_LOCAL_OPERATOR_ELEMENTS,
    resource_limits: GCAPEPSResourceLimits | None = None,
    routed_rank_products=None,
    refactor_operator_schmidt_products=None,
    float64_route_identity_gauges=False,
    routing_tree: RoutedTree | None = None,
) -> TreePEPOLowering:
    """Mutate an owned raw gauged PEPS by one exact coherent operator sum.

    Existing PEPS bonds are fused with a term-label bond only on the routed
    tree. If a routed old bond has an external Vidal gauge ``g[i]``, the fused
    gauge is ``g[(i, alpha)] = g[i]``. No SVD, cutoff, compression, or global
    direct sum is used. All exact-shape resource guards run before any local
    operator block is allocated. ``routed_rank_products`` optionally supplies
    the per-edge products from earlier adapter-level routed constructions.
    """

    if not isinstance(float64_route_identity_gauges, bool):
        raise TypeError("float64_route_identity_gauges must be a bool")
    if not isinstance(operator, CoherentPauliSum):
        raise TypeError("operator must be a CoherentPauliSum")
    limits = _resolve_resource_limits(
        resource_limits=resource_limits,
        max_local_operator_elements=max_local_operator_elements,
    )
    sites = tuple(site_order)
    if operator.num_qubits != len(sites):
        raise ValueError("operator width does not match site_order")
    if len(set(sites)) != len(sites):
        raise ValueError("site_order must contain unique sites")
    if set(sites) != set(psi.sites):
        raise ValueError("site_order does not match the PEPS sites")
    for site in sites:
        tensor = psi[site]
        if not isinstance(tensor, Tensor):
            raise ValueError("every PEPS site must own exactly one tensor")
        physical_index = psi.site_ind(site)
        if physical_index not in tensor.inds:
            raise ValueError("PEPS site tensor is missing its physical index")
        if int(psi.ind_size(physical_index)) != 2:
            raise ValueError("PEPS physical index must have dimension two")
        _require_numpy_complex128_tensor(
            tensor,
            name=f"PEPS site {site}",
        )
    _validate_gauges_for_peps(psi=psi, gauges=gauges)

    canonical_terms = operator.require_nonzero()
    rank = len(canonical_terms)
    graph_edges = tuple(tuple(edge) for edge in graph_edges)
    if any(len(edge) != 2 for edge in graph_edges):
        raise ValueError("every graph edge must contain exactly two sites")
    declared_graph = {_edge_key(*edge) for edge in graph_edges}
    actual_graph = {_edge_key(*edge) for edge in psi.gen_bond_coos()}
    if declared_graph != actual_graph or len(declared_graph) != len(
        graph_edges
    ):
        raise ValueError("declared graph edges do not match the PEPS graph")
    dependence_sites = tuple(
        sites[qubit] for qubit in operator.dependence_set
    )
    if routing_tree is None:
        tree = plan_pauli_sum_routing(
            operator=operator,
            site_order=sites,
            graph_edges=graph_edges,
        )
    else:
        tree = _validate_precomputed_routing_tree(
            tree=routing_tree,
            sites=sites,
            graph_edges=graph_edges,
            dependence_sites=dependence_sites,
        )
    tree_edge_keys = {_edge_key(*edge) for edge in tree.edges}
    site_to_qubit = {site: qubit for qubit, site in enumerate(sites)}

    old_bonds = {}
    before_dimensions = {}
    normalized_edges = []
    for left, right in graph_edges:
        key = _edge_key(left, right)
        bond = psi.bond(left, right)
        old_bonds[key] = bond
        before_dimensions[key] = int(psi.bond_size(left, right))
        normalized_edges.append(
            (
                (left, right)
                if site_to_qubit[left] < site_to_qubit[right]
                else (right, left)
            )
        )

    prior_rank_products = _normalize_routed_rank_products(
        routed_rank_products=routed_rank_products,
        graph_edges=graph_edges,
    )
    prior_refactor_products = _normalize_refactor_operator_schmidt_products(
        refactor_operator_schmidt_products=(
            refactor_operator_schmidt_products
        ),
        graph_edges=graph_edges,
    )
    edge_predictions = {}
    for site_edge in normalized_edges:
        key = _edge_key(*site_edge)
        routed = key in tree_edge_keys
        operator_bond = rank if routed else 1
        predicted_bond = before_dimensions[key] * operator_bond
        pepo_factor = operator_bond
        refactor_factor = 1
        product_before = prior_rank_products[key]
        product_after = product_before * pepo_factor
        refactor_product_before = prior_refactor_products[key]
        refactor_product_after = refactor_product_before * refactor_factor
        total_product_before = product_before * refactor_product_before
        total_product_after = (
            total_product_before * pepo_factor * refactor_factor
        )
        _enforce_resource_guard(
            metric="max_predicted_bond_dimension",
            predicted=predicted_bond,
            limit=limits.max_predicted_bond_dimension,
            detail="predicted routed PEPS bond exceeds resource guard",
        )
        _enforce_resource_guard(
            metric="max_routed_rank_product",
            predicted=product_after,
            limit=limits.max_routed_rank_product,
            detail="routed-rank product exceeds resource guard",
        )
        _enforce_resource_guard(
            metric="max_total_bond_growth_product",
            predicted=total_product_after,
            limit=limits.max_total_bond_growth_product,
            detail="total bond-growth product exceeds resource guard",
        )
        edge_predictions[key] = (
            operator_bond,
            predicted_bond,
            pepo_factor,
            refactor_factor,
            product_before,
            product_after,
            refactor_product_before,
            refactor_product_after,
            total_product_before,
            total_product_after,
        )

    incident_edges = {site: [] for site in sites}
    for edge in tree.edges:
        for site in edge:
            incident_edges[site].append(edge)
    for site in sites:
        incident_edges[site].sort(
            key=lambda edge: (
                site_to_qubit[edge[0]],
                site_to_qubit[edge[1]],
            )
        )

    tree_vertices = set(tree.vertices)
    site_plans = []
    for qubit, site in enumerate(sites):
        if site not in tree_vertices:
            code = canonical_terms[0].word.codes[qubit]
            if any(
                term.word.codes[qubit] != code for term in canonical_terms[1:]
            ):
                raise ValueError(
                    "routing tree omits a dependent operator site"
                )
        degree = len(incident_edges[site]) if site in tree_vertices else 0
        operator_elements = 4 * rank**degree
        state_elements_before = int(psi[site].data.size)
        predicted_state_elements = state_elements_before * rank**degree
        _enforce_resource_guard(
            metric="max_local_operator_elements",
            predicted=operator_elements,
            limit=limits.max_local_operator_elements,
            detail="routed local operator tensor exceeds element guard",
        )
        _enforce_resource_guard(
            metric="max_local_candidate_tensor_elements",
            predicted=predicted_state_elements,
            limit=limits.max_local_candidate_tensor_elements,
            detail="predicted local PEPS tensor exceeds resource guard",
        )
        site_plans.append(
            _SiteConstructionPlan(
                site=site,
                qubit=qubit,
                routed_tree_degree=degree,
                operator_elements=operator_elements,
                state_elements_before=state_elements_before,
                predicted_state_elements_after=predicted_state_elements,
            )
        )

    _enforce_resource_guard(
        metric="max_total_operator_elements",
        predicted=sum(plan.operator_elements for plan in site_plans),
        limit=limits.max_total_operator_elements,
        detail="total local operator tensors exceed resource guard",
    )
    _enforce_resource_guard(
        metric="max_total_candidate_tensor_elements",
        predicted=sum(
            plan.predicted_state_elements_after for plan in site_plans
        ),
        limit=limits.max_total_candidate_tensor_elements,
        detail="predicted total PEPS tensors exceed resource guard",
    )

    route_indices = {
        _edge_key(*edge): rand_uuid("_GCAPEPS_TERM") for edge in tree.edges
    }
    incident = {
        site: tuple(
            (edge, route_indices[_edge_key(*edge)])
            for edge in incident_edges[site]
        )
        for site in sites
    }
    gauges_before = {index: value.copy() for index, value in gauges.items()}
    new_tensors = {}
    plans_by_site = {plan.site: plan for plan in site_plans}
    for qubit, site in enumerate(sites):
        physical_index = psi.site_ind(site)
        original = psi[site].copy()
        input_index = rand_uuid("_GCAPEPS_INPUT")
        original.reindex_({physical_index: input_index})

        site_incident = incident[site]
        if site in tree_vertices:
            block = _local_pepo_block(
                canonical_terms=canonical_terms,
                qubit=qubit,
                incident_count=len(site_incident),
                is_root=(site == tree.root),
            )
            auxiliary_indices = tuple(
                route_index for _, route_index in site_incident
            )
        else:
            code = canonical_terms[0].word.codes[qubit]
            block = PAULI_MATRICES[code]
            auxiliary_indices = ()

        if convert_array is not None:
            block = convert_array(block)
        block = _require_numpy_complex128_array(
            block,
            name=f"local PEPO block at site {site}",
        )
        local_operator = Tensor(
            block,
            inds=(
                physical_index,
                input_index,
                *auxiliary_indices,
            ),
        )
        updated = tensor_contract(original, local_operator)
        updated_data = _require_numpy_complex128_tensor(
            updated,
            name=f"updated PEPS site {site}",
        )
        predicted = plans_by_site[site].predicted_state_elements_after
        if int(updated_data.size) != predicted:
            raise ValueError(
                "local PEPO contraction violates predicted tensor size"
            )
        new_tensors[site] = updated

    for site, tensor in new_tensors.items():
        psi[site] = tensor

    for edge in tree.edges:
        key = _edge_key(*edge)
        bond = old_bonds[key]
        route_index = route_indices[key]
        if float64_route_identity_gauges and bond in gauges:
            old_gauge = gauges[bond]
            if (
                not isinstance(old_gauge, np.ndarray)
                or old_gauge.dtype != np.dtype(np.float64)
            ):
                raise TypeError(
                    "compressed route input gauge must be float64"
                )
            gauges[route_index] = np.ones(rank, dtype=np.float64)
        tensor_multifuse(
            tuple(psi[site] for site in edge),
            (bond, route_index),
            gauges=gauges,
            bond_ind=bond,
        )

    site_tensor_updates = []
    for plan in site_plans:
        tensor = psi[plan.site]
        data = _require_numpy_complex128_tensor(
            tensor,
            name=f"lowered PEPS site {plan.site}",
        )
        observed = int(data.size)
        if observed != plan.predicted_state_elements_after:
            raise ValueError(
                "multifused PEPS tensor violates predicted tensor size"
            )
        site_tensor_updates.append(
            SiteTensorUpdate(
                site=plan.site,
                qubit=plan.qubit,
                routed_tree_degree=plan.routed_tree_degree,
                operator_elements=plan.operator_elements,
                operator_payload_bytes=(
                    plan.operator_elements * COMPLEX128_BYTES_PER_ELEMENT
                ),
                state_elements_before=plan.state_elements_before,
                state_payload_bytes_before=(
                    plan.state_elements_before * COMPLEX128_BYTES_PER_ELEMENT
                ),
                predicted_state_elements_after=(
                    plan.predicted_state_elements_after
                ),
                predicted_state_payload_bytes_after=(
                    plan.predicted_state_elements_after
                    * COMPLEX128_BYTES_PER_ELEMENT
                ),
                state_elements_after=observed,
                state_payload_bytes_after=(
                    observed * COMPLEX128_BYTES_PER_ELEMENT
                ),
                state_backend_before="numpy",
                state_dtype_before="complex128",
                state_backend_after=tensor.backend,
                state_dtype_after=str(data.dtype),
            )
        )
    resource_ledger = PEPOConstructionLedger.from_site_tensors(
        limits=limits,
        site_tensors=site_tensor_updates,
    )

    edge_bonds = []
    seen_keys = set()
    for site_edge in normalized_edges:
        key = _edge_key(*site_edge)
        if key in seen_keys:
            raise ValueError("graph edge ledger contains a duplicate")
        seen_keys.add(key)
        bond = old_bonds[key]
        before = before_dimensions[key]
        routed = key in tree_edge_keys
        (
            operator_bond,
            expected,
            pepo_factor,
            refactor_factor,
            product_before,
            product_after,
            refactor_product_before,
            refactor_product_after,
            total_product_before,
            total_product_after,
        ) = edge_predictions[key]
        after = int(psi.bond_size(*site_edge))
        if after != expected:
            raise ValueError(
                "tree PEPO bond invariant failed for "
                f"{site_edge}: {after} != {expected}"
            )
        if bond in gauges and int(np.asarray(gauges[bond]).size) != after:
            raise ValueError(
                f"gauge dimension disagrees with routed bond {site_edge}"
            )
        gauge_before = gauges_before.get(bond)
        gauge_after = gauges.get(bond)
        if gauge_before is None:
            if gauge_after is not None:
                raise ValueError(
                    "lowering created an unexpected explicit gauge"
                )
        else:
            expected_gauge = (
                np.kron(
                    gauge_before,
                    np.ones(rank, dtype=gauge_before.dtype),
                )
                if routed
                else gauge_before
            )
            if gauge_after is None:
                raise ValueError("lowering removed an explicit gauge")
            checked_gauge_after = _require_numpy_gauge(
                gauge_after,
                name=f"PEPS gauge {bond}",
            )
            if not np.array_equal(checked_gauge_after, expected_gauge):
                raise ValueError("lowering changed a gauge inconsistently")
        edge_bonds.append(
            EdgeBondUpdate(
                site_edge=site_edge,
                qubit_edge=tuple(site_to_qubit[site] for site in site_edge),
                bond_index=bond,
                routed=routed,
                state_bond_before=before,
                operator_bond=operator_bond,
                construction_bound=expected,
                predicted_state_bond_after=expected,
                state_bond_after=after,
                routed_rank_product_before=product_before,
                routed_rank_product_after=product_after,
                compressed=False,
                gauge_present_before=(gauge_before is not None),
                gauge_size_before=(
                    None if gauge_before is None else int(gauge_before.size)
                ),
                gauge_size_after=(
                    None if gauge_after is None else int(gauge_after.size)
                ),
                pepo_rank_factor=pepo_factor,
                refactor_operator_schmidt_factor=refactor_factor,
                refactor_operator_schmidt_product_before=(
                    refactor_product_before
                ),
                refactor_operator_schmidt_product_after=(
                    refactor_product_after
                ),
                total_bond_growth_product_before=total_product_before,
                total_bond_growth_product_after=total_product_after,
            )
        )

    if seen_keys != {_edge_key(*edge) for edge in graph_edges}:
        raise ValueError("edge bond ledger does not cover the graph")
    lowering = TreePEPOLowering(
        tree=tree,
        declared_term_count=operator.declared_term_count,
        active_term_count=rank,
        union_support=operator.union_support,
        dependence_set=operator.dependence_set,
        edge_bonds=tuple(edge_bonds),
        gauge_strategy="extend_raw_vidal_gauge_over_term_label",
        max_local_operator_elements=limits.max_local_operator_elements,
        resource_ledger=resource_ledger,
    )
    validate_lowering_against_peps(
        psi=psi,
        gauges=gauges,
        lowering=lowering,
        expected_operator=operator,
        expected_site_order=sites,
        expected_resource_limits=limits,
        expected_routed_rank_products=prior_rank_products,
        expected_gauges_before=gauges_before,
        expected_refactor_operator_schmidt_products=(prior_refactor_products),
    )
    psi.check()
    return lowering
