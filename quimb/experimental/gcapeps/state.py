"""Frame-aware operation router for the experimental GCAPEPS adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ._numerics import finite_float64_scalar
from .carrier import QuimbPEPSCarrier, ResidualUpdate
from .coherent import CoherentPauliSum, CoherentPauliTerm
from .frame import CliffordFrame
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
    ) -> ResidualUpdate: ...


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
    ) -> "GCAPEPSState":
        """Construct from a Quimb simple-update PEPS circuit."""

        carrier = QuimbPEPSCarrier(
            circuit,
            site_order=site_order,
            contraction_optimize=contraction_optimize,
            pauli_rotation_strategy=pauli_rotation_strategy,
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

    def apply_clifford(self, operation: object) -> RoutingEvent:
        """Route a physical Clifford entirely through the frame."""

        frame_candidate = self._frame.copy()
        frame_before = frame_candidate.revision
        gates_before = self._carrier.num_gates
        bond_before = self._carrier.max_bond_dimension
        residual_revision = _residual_revision(self._carrier)
        frame_candidate.apply_clifford(operation)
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
        self._frame = frame_candidate
        self._events.append(event)
        return event

    def apply_pauli_rotation(
        self,
        word: QubitPauliWord,
        angle_radians: float,
    ) -> RoutingEvent:
        """Pull back and coherently apply a physical Pauli rotation."""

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
        pulled = self._frame.pullback_pauli(word)
        carrier_candidate = self._carrier.copy()
        gates_before = carrier_candidate.num_gates
        bond_before = carrier_candidate.max_bond_dimension
        residual_revision_before = _residual_revision(carrier_candidate)
        update = carrier_candidate.apply_pauli_rotation(pulled, angle)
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
        self._carrier = carrier_candidate
        self._events.append(event)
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
