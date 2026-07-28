"""Fail-closed construction resources for the experimental GCAPEPS carrier."""

from __future__ import annotations

from dataclasses import dataclass, fields

DEFAULT_MAX_LOCAL_OPERATOR_ELEMENTS = 1 << 24
COMPLEX128_BYTES_PER_ELEMENT = 16


@dataclass(frozen=True)
class GCAPEPSResourceLimits:
    """Optional exact-shape guards for one tree-PEPO construction.

    These limits bound allocation and representation growth only. They are not
    truncation thresholds, accuracy estimates, or state/Record guarantees.
    """

    max_local_operator_elements: int | None = (
        DEFAULT_MAX_LOCAL_OPERATOR_ELEMENTS
    )
    max_total_operator_elements: int | None = None
    max_local_candidate_tensor_elements: int | None = None
    max_total_candidate_tensor_elements: int | None = None
    max_predicted_bond_dimension: int | None = None
    max_routed_rank_product: int | None = None
    max_total_bond_growth_product: int | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{field.name} must be a positive integer or None"
                )


class PEPOResourceError(ValueError):
    """A structured preflight refusal before PEPO construction allocation."""

    def __init__(
        self,
        *,
        stage: str,
        metric: str,
        predicted: int,
        limit: int,
        detail: str | None = None,
    ) -> None:
        self.stage = stage
        self.metric = metric
        self.predicted = predicted
        self.limit = limit
        description = metric if detail is None else detail
        super().__init__(
            f"{description}: {predicted} > {limit} "
            f"(stage={stage}, metric={metric})"
        )


@dataclass(frozen=True)
class SiteTensorUpdate:
    """Exact-shape construction evidence for one PEPS site tensor."""

    site: object
    qubit: int
    routed_tree_degree: int
    operator_elements: int
    operator_payload_bytes: int
    state_elements_before: int
    state_payload_bytes_before: int
    predicted_state_elements_after: int
    predicted_state_payload_bytes_after: int
    state_elements_after: int
    state_payload_bytes_after: int
    state_backend_before: str
    state_dtype_before: str
    state_backend_after: str
    state_dtype_after: str


@dataclass(frozen=True)
class PEPOConstructionLedger:
    """Aggregate exact-shape metrics for one completed construction.

    Byte counts include only logical complex128 tensor payload. They exclude
    Python objects, temporary contractions, allocator overhead, and process
    resident memory.
    """

    limits: GCAPEPSResourceLimits
    site_tensors: tuple[SiteTensorUpdate, ...]
    complex128_bytes_per_element: int
    operator_elements_total: int
    operator_elements_largest_site: int
    operator_payload_bytes_total: int
    operator_payload_bytes_largest_site: int
    state_elements_before_total: int
    state_elements_before_largest_site: int
    state_payload_bytes_before_total: int
    predicted_state_elements_after_total: int
    predicted_state_elements_after_largest_site: int
    predicted_state_payload_bytes_after_total: int
    state_elements_after_total: int
    state_elements_after_largest_site: int
    state_payload_bytes_after_total: int
    epistemic_class: str = "numerical_only_resource_diagnostic"

    @classmethod
    def from_site_tensors(
        cls,
        *,
        limits: GCAPEPSResourceLimits,
        site_tensors,
    ) -> "PEPOConstructionLedger":
        """Freeze aggregate metrics from completed per-site evidence."""

        rows = tuple(site_tensors)
        if not rows:
            raise ValueError("construction ledger needs at least one site")
        if any(not isinstance(row, SiteTensorUpdate) for row in rows):
            raise TypeError(
                "site_tensors must contain only SiteTensorUpdate values"
            )
        return cls(
            limits=limits,
            site_tensors=rows,
            complex128_bytes_per_element=COMPLEX128_BYTES_PER_ELEMENT,
            operator_elements_total=sum(row.operator_elements for row in rows),
            operator_elements_largest_site=max(
                row.operator_elements for row in rows
            ),
            operator_payload_bytes_total=sum(
                row.operator_payload_bytes for row in rows
            ),
            operator_payload_bytes_largest_site=max(
                row.operator_payload_bytes for row in rows
            ),
            state_elements_before_total=sum(
                row.state_elements_before for row in rows
            ),
            state_elements_before_largest_site=max(
                row.state_elements_before for row in rows
            ),
            state_payload_bytes_before_total=sum(
                row.state_payload_bytes_before for row in rows
            ),
            predicted_state_elements_after_total=sum(
                row.predicted_state_elements_after for row in rows
            ),
            predicted_state_elements_after_largest_site=max(
                row.predicted_state_elements_after for row in rows
            ),
            predicted_state_payload_bytes_after_total=sum(
                row.predicted_state_payload_bytes_after for row in rows
            ),
            state_elements_after_total=sum(
                row.state_elements_after for row in rows
            ),
            state_elements_after_largest_site=max(
                row.state_elements_after for row in rows
            ),
            state_payload_bytes_after_total=sum(
                row.state_payload_bytes_after for row in rows
            ),
        )
