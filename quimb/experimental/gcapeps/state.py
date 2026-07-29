"""Frame-aware operation router for the experimental GCAPEPS adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ._numerics import finite_float64_scalar
from .carrier import QuimbPEPSCarrier, ResidualUpdate
from .coherent import CoherentPauliSum, CoherentPauliTerm
from .frame import CliffordFrame
from .ownership import (
    _emit_ownership_event,
    _prepend_ownership_context,
    _require_optional_ownership_callback,
)
from .pauli import QubitPauliWord


@runtime_checkable
class PauliRotationCarrier(Protocol):
    """Minimal residual-carrier seam used by the first GCAPEPS slice."""

    @property
    def num_qubits(self) -> int: ...

    @property
    def backend_name(self) -> str: ...

    @property
    def num_gates(self) -> int: ...

    @property
    def max_bond_dimension(self) -> int: ...

    def copy(self) -> "PauliRotationCarrier": ...

    def apply_pauli_rotation(
        self,
        word: QubitPauliWord,
        angle_radians: float,
        *,
        span_factory=None,
        ownership_callback=None,
    ) -> ResidualUpdate: ...


def _require_optional_span_factory(span_factory) -> None:
    """Fail closed before an instrumented state transition."""

    if span_factory is not None and not callable(span_factory):
        raise TypeError("span_factory must be callable or None")


def _residual_revision(carrier: PauliRotationCarrier) -> int:
    """Read adapter revision without widening the minimal carrier protocol."""

    return int(getattr(carrier, "residual_revision", carrier.num_gates))


@dataclass(frozen=True)
class RoutingEvent:
    """Audit row for one frame or residual routing decision."""

    column: int
    round_index: int
    operation: str
    frame_backend: str
    residual_backend: str
    frame_revision_before: int
    frame_revision_after: int
    physical_pauli: str | None
    pulled_back_pauli: str | None
    peps_gate_count_before: int
    peps_gate_count_after: int
    max_bond_before: int
    max_bond_after: int
    residual_update: ResidualUpdate | None
    residual_revision_before: int = 0
    residual_revision_after: int = 0
    physical_terms: tuple[str, ...] = ()
    pulled_back_terms: tuple[str, ...] = ()


class GCAPEPSState:
    """A Clifford frame and persistent Quimb PEPS residual.

    The invariant is ``|psi> = C |phi>``. Physical Clifford operations update
    only ``C``. A physical Pauli rotation is pulled back once and sent to the
    residual carrier as one coherent operation.

    There is deliberately no hybrid measurement API yet. Local measure-reset
    mechanics are available on :class:`QuimbPEPSCarrier`; pulled projectors
    still need the branch, normalization, reset, and Record instrument layer.
    """

    def __init__(
        self,
        frame: CliffordFrame,
        carrier: PauliRotationCarrier,
        *,
        round_index: int = 0,
        events=(),
    ):
        if not isinstance(frame, CliffordFrame):
            raise TypeError("frame does not satisfy CliffordFrame")
        if not isinstance(carrier, PauliRotationCarrier):
            raise TypeError("carrier does not satisfy PauliRotationCarrier")
        if frame.num_qubits != carrier.num_qubits:
            raise ValueError("frame and carrier widths differ")
        if isinstance(round_index, bool) or not isinstance(round_index, int):
            raise TypeError("round_index must be an integer")
        if round_index < 0:
            raise ValueError("round_index must be nonnegative")
        checked_events = tuple(events)
        if any(
            not isinstance(event, RoutingEvent) for event in checked_events
        ):
            raise TypeError("events contains a non-RoutingEvent")
        if tuple(event.column for event in checked_events) != tuple(
            range(len(checked_events))
        ):
            raise ValueError("event columns must be contiguous from zero")
        self._frame = frame.copy()
        self._carrier = carrier.copy()
        self._round_index = round_index
        self._events = list(checked_events)

    @classmethod
    def from_quimb(
        cls,
        frame: CliffordFrame,
        circuit,
        *,
        site_order=None,
        contraction_optimize="auto-hq",
        pauli_rotation_strategy="exact_tree",
        compression_evidence=False,
    ) -> "GCAPEPSState":
        """Construct from a Quimb simple-update PEPS circuit."""

        carrier = QuimbPEPSCarrier(
            circuit,
            site_order=site_order,
            contraction_optimize=contraction_optimize,
            pauli_rotation_strategy=pauli_rotation_strategy,
            compression_evidence=compression_evidence,
        )
        return cls(frame, carrier)

    @property
    def num_qubits(self) -> int:
        """Number of qubits represented by the hybrid state."""

        return self._frame.num_qubits

    @property
    def round_index(self) -> int:
        """Current persistent execution round."""

        return self._round_index

    @property
    def events(self) -> tuple[RoutingEvent, ...]:
        """Immutable routing ledger."""

        return tuple(self._events)

    @property
    def frame(self) -> CliffordFrame:
        """Return an independent frame snapshot."""

        return self._frame.copy()

    @property
    def carrier(self) -> PauliRotationCarrier:
        """Return an independent residual-carrier snapshot."""

        return self._carrier.copy()

    def copy(self) -> "GCAPEPSState":
        """Return an independent hybrid branch."""

        return GCAPEPSState(
            self._frame,
            self._carrier,
            round_index=self._round_index,
            events=self._events,
        )

    def apply_clifford(
        self,
        operation: object,
        *,
        span_factory=None,
        ownership_callback=None,
    ) -> RoutingEvent:
        """Route a physical Clifford entirely through the frame."""

        _require_optional_span_factory(span_factory)
        if ownership_callback is not None:
            _require_optional_ownership_callback(ownership_callback)
        frame_candidate = self._frame.copy()
        if ownership_callback is not None:
            candidate_roots = (
                self._carrier,
                self._frame,
                self._events,
                frame_candidate,
            )
            candidate_roles = (
                "state_committed_carrier",
                "state_frame",
                "state_routing_history",
                "frame_candidate",
            )
            _emit_ownership_event(
                ownership_callback,
                "acquire",
                candidate_roots,
                scope="state",
                checkpoint="frame_candidate_copy",
                root_roles=candidate_roles,
                transition_roles=("frame_candidate",),
            )
            _emit_ownership_event(
                ownership_callback,
                "sample",
                candidate_roots,
                scope="state",
                checkpoint="frame_candidate_copy",
                root_roles=candidate_roles,
            )
            del candidate_roots
        frame_before = frame_candidate.revision
        gates_before = self._carrier.num_gates
        bond_before = self._carrier.max_bond_dimension
        residual_revision = _residual_revision(self._carrier)
        if ownership_callback is not None:
            _emit_ownership_event(
                ownership_callback,
                "sample",
                (
                    self._carrier,
                    self._frame,
                    self._events,
                    frame_candidate,
                ),
                scope="state",
                checkpoint="pre_frame_composition",
                root_roles=candidate_roles,
            )
        if span_factory is None:
            frame_candidate.apply_clifford(operation)
        else:
            with span_factory("frame_composition"):
                frame_candidate.apply_clifford(operation)
        if ownership_callback is not None:
            _emit_ownership_event(
                ownership_callback,
                "sample",
                (
                    self._carrier,
                    self._frame,
                    self._events,
                    frame_candidate,
                ),
                scope="state",
                checkpoint="post_frame_composition",
                root_roles=candidate_roles,
            )
        event = RoutingEvent(
            column=len(self._events),
            round_index=self._round_index,
            operation="clifford_frame_update",
            frame_backend=frame_candidate.backend_name,
            residual_backend=self._carrier.backend_name,
            frame_revision_before=frame_before,
            frame_revision_after=frame_candidate.revision,
            physical_pauli=None,
            pulled_back_pauli=None,
            peps_gate_count_before=gates_before,
            peps_gate_count_after=self._carrier.num_gates,
            max_bond_before=bond_before,
            max_bond_after=self._carrier.max_bond_dimension,
            residual_update=None,
            residual_revision_before=residual_revision,
            residual_revision_after=residual_revision,
        )
        if ownership_callback is None:
            self._frame = frame_candidate
            self._events.append(event)
            return event

        _emit_ownership_event(
            ownership_callback,
            "sample",
            (
                self._carrier,
                self._frame,
                self._events,
                frame_candidate,
                event,
            ),
            scope="state",
            checkpoint="pre_frame_commit",
            root_roles=(
                "state_committed_carrier",
                "state_frame",
                "state_routing_history",
                "frame_candidate",
                "pending_routing_event",
            ),
        )
        predecessor_frame = self._frame
        predecessor_events = self._events
        committed_events = list(predecessor_events)
        committed_events.append(event)
        try:
            self._frame = frame_candidate
            self._events = committed_events
            _emit_ownership_event(
                ownership_callback,
                "sample",
                (
                    self._carrier,
                    self._frame,
                    predecessor_frame,
                    self._events,
                ),
                scope="state",
                checkpoint="post_frame_commit",
                root_roles=(
                    "state_committed_carrier",
                    "state_frame",
                    "frame_predecessor",
                    "state_routing_history",
                ),
            )
            _emit_ownership_event(
                ownership_callback,
                "release",
                (self._carrier, self._frame, self._events),
                scope="state",
                checkpoint="frame_predecessor_release",
                root_roles=(
                    "state_committed_carrier",
                    "state_frame",
                    "state_routing_history",
                ),
                transition_roles=("frame_predecessor",),
            )
        except BaseException:
            self._frame = predecessor_frame
            self._events = predecessor_events
            raise
        del predecessor_frame, predecessor_events
        return event

    def apply_pauli_rotation(
        self,
        word: QubitPauliWord,
        angle_radians: float,
        *,
        span_factory=None,
        ownership_callback=None,
    ) -> RoutingEvent:
        """Pull back and coherently apply a physical Pauli rotation.

        ``span_factory`` is forwarded only when explicitly supplied.
        ``ownership_callback`` is an independent synchronous logical-memory
        seam; it must not retain the live roots it receives.
        """
        _require_optional_span_factory(span_factory)
        if ownership_callback is not None:
            _require_optional_ownership_callback(ownership_callback)

        if not isinstance(word, QubitPauliWord):
            raise TypeError("word must be a QubitPauliWord")
        if word.num_qubits != self.num_qubits:
            raise ValueError("Pauli width does not match state width")
        if not word.is_hermitian:
            raise ValueError("physical Pauli rotation must be Hermitian")
        angle = finite_float64_scalar(
            angle_radians,
            name="angle_radians",
        )
        if ownership_callback is not None:
            _emit_ownership_event(
                ownership_callback,
                "sample",
                (self._carrier, self._frame, self._events),
                scope="state",
                checkpoint="pre_signed_pullback",
                root_roles=(
                    "state_committed_carrier",
                    "state_frame",
                    "state_routing_history",
                ),
            )
        if span_factory is None:
            pulled = self._frame.pullback_pauli(word)
        else:
            with span_factory("signed_pullback"):
                pulled = self._frame.pullback_pauli(word)
        if ownership_callback is not None:
            _emit_ownership_event(
                ownership_callback,
                "sample",
                (
                    self._carrier,
                    self._frame,
                    self._events,
                    pulled,
                ),
                scope="state",
                checkpoint="post_signed_pullback",
                root_roles=(
                    "state_committed_carrier",
                    "state_frame",
                    "state_routing_history",
                    "signed_pullback_result",
                ),
            )
        carrier_candidate = self._carrier.copy()
        if ownership_callback is not None:
            outer_roots = (
                self._carrier,
                self._frame,
                self._events,
                carrier_candidate,
                pulled,
            )
            outer_roles = (
                "state_committed_carrier",
                "state_frame",
                "state_routing_history",
                "state_carrier_candidate",
                "signed_pullback_result",
            )
            _emit_ownership_event(
                ownership_callback,
                "acquire",
                outer_roots,
                scope="state",
                checkpoint="outer_carrier_copy",
                root_roles=outer_roles,
                transition_roles=("state_carrier_candidate",),
            )
            _emit_ownership_event(
                ownership_callback,
                "sample",
                outer_roots,
                scope="state",
                checkpoint="outer_carrier_copy",
                root_roles=outer_roles,
            )
            del outer_roots
            carrier_ownership_callback = _prepend_ownership_context(
                ownership_callback,
                roots=(self._carrier, self._frame, self._events, pulled),
                root_roles=(
                    "state_committed_carrier",
                    "state_frame",
                    "state_routing_history",
                    "signed_pullback_result",
                ),
                scope_prefix="state",
            )
        else:
            carrier_ownership_callback = None
        gates_before = carrier_candidate.num_gates
        bond_before = carrier_candidate.max_bond_dimension
        residual_revision_before = _residual_revision(carrier_candidate)
        if span_factory is None and carrier_ownership_callback is None:
            update = carrier_candidate.apply_pauli_rotation(pulled, angle)
        elif span_factory is None:
            update = carrier_candidate.apply_pauli_rotation(
                pulled,
                angle,
                ownership_callback=carrier_ownership_callback,
            )
        elif carrier_ownership_callback is None:
            update = carrier_candidate.apply_pauli_rotation(
                pulled,
                angle,
                span_factory=span_factory,
            )
        else:
            update = carrier_candidate.apply_pauli_rotation(
                pulled,
                angle,
                span_factory=span_factory,
                ownership_callback=carrier_ownership_callback,
            )
        if carrier_ownership_callback is not None:
            del carrier_ownership_callback
        event = RoutingEvent(
            column=len(self._events),
            round_index=self._round_index,
            operation="pulled_pauli_rotation",
            frame_backend=self._frame.backend_name,
            residual_backend=carrier_candidate.backend_name,
            frame_revision_before=self._frame.revision,
            frame_revision_after=self._frame.revision,
            physical_pauli=str(word),
            pulled_back_pauli=str(pulled),
            peps_gate_count_before=gates_before,
            peps_gate_count_after=carrier_candidate.num_gates,
            max_bond_before=bond_before,
            max_bond_after=carrier_candidate.max_bond_dimension,
            residual_update=update,
            residual_revision_before=residual_revision_before,
            residual_revision_after=_residual_revision(carrier_candidate),
            physical_terms=(str(word),),
            pulled_back_terms=(str(pulled),),
        )
        del pulled
        if ownership_callback is None:
            self._carrier = carrier_candidate
            self._events.append(event)
            return event

        _emit_ownership_event(
            ownership_callback,
            "sample",
            (
                self._carrier,
                self._frame,
                self._events,
                carrier_candidate,
                event,
            ),
            scope="state",
            checkpoint="pre_state_commit",
            root_roles=(
                "state_committed_carrier",
                "state_frame",
                "state_routing_history",
                "state_carrier_candidate",
                "pending_routing_event",
            ),
        )
        predecessor_carrier = self._carrier
        predecessor_events = self._events
        committed_events = list(predecessor_events)
        committed_events.append(event)
        try:
            self._carrier = carrier_candidate
            self._events = committed_events
            _emit_ownership_event(
                ownership_callback,
                "sample",
                (
                    self._carrier,
                    predecessor_carrier,
                    self._frame,
                    self._events,
                ),
                scope="state",
                checkpoint="post_state_commit",
                root_roles=(
                    "state_committed_carrier",
                    "state_predecessor_carrier",
                    "state_frame",
                    "state_routing_history",
                ),
            )
            _emit_ownership_event(
                ownership_callback,
                "release",
                (self._carrier, self._frame, self._events),
                scope="state",
                checkpoint="state_predecessor_release",
                root_roles=(
                    "state_committed_carrier",
                    "state_frame",
                    "state_routing_history",
                ),
                transition_roles=("state_predecessor_carrier",),
            )
        except BaseException:
            self._carrier = predecessor_carrier
            self._events = predecessor_events
            raise
        del predecessor_carrier, predecessor_events
        return event

    def apply_coherent_pauli_sum(
        self,
        operator: CoherentPauliSum,
    ) -> RoutingEvent:
        """Pull back all signed terms, then lower one coherent sum."""

        if not isinstance(operator, CoherentPauliSum):
            raise TypeError("operator must be a CoherentPauliSum")
        if operator.num_qubits != self.num_qubits:
            raise ValueError("operator width does not match state width")
        pulled = CoherentPauliSum(
            tuple(
                CoherentPauliTerm(
                    term.coefficient,
                    self._frame.pullback_pauli(term.word),
                )
                for term in operator.terms
            )
        )
        carrier_candidate = self._carrier.copy()
        apply_sum = getattr(
            carrier_candidate,
            "apply_coherent_pauli_sum",
            None,
        )
        if apply_sum is None:
            raise TypeError(
                "residual carrier has no coherent Pauli-sum lowerer"
            )
        gates_before = carrier_candidate.num_gates
        bond_before = carrier_candidate.max_bond_dimension
        revision_before = _residual_revision(carrier_candidate)
        update = apply_sum(pulled)
        event = RoutingEvent(
            column=len(self._events),
            round_index=self._round_index,
            operation="pulled_coherent_pauli_sum",
            frame_backend=self._frame.backend_name,
            residual_backend=carrier_candidate.backend_name,
            frame_revision_before=self._frame.revision,
            frame_revision_after=self._frame.revision,
            physical_pauli=None,
            pulled_back_pauli=None,
            peps_gate_count_before=gates_before,
            peps_gate_count_after=carrier_candidate.num_gates,
            max_bond_before=bond_before,
            max_bond_after=carrier_candidate.max_bond_dimension,
            residual_update=update,
            residual_revision_before=revision_before,
            residual_revision_after=_residual_revision(carrier_candidate),
            physical_terms=tuple(
                f"{term.coefficient!r}*{term.word}" for term in operator.terms
            ),
            pulled_back_terms=tuple(
                f"{term.coefficient!r}*{term.word}" for term in pulled.terms
            ),
        )
        self._carrier = carrier_candidate
        self._events.append(event)
        return event

    def advance_round(self) -> int:
        """Advance the cursor without rebuilding the frame or PEPS state."""

        self._round_index += 1
        return self._round_index
