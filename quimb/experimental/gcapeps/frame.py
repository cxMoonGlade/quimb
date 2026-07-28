"""Optional Clifford-frame backends for the experimental GCAPEPS adapter."""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import importlib.util
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .pauli import QubitPauliWord


SDIM_SUPPORTED_VERSION = "1.3.3"
SDIM_INSPECTED_COMMIT = "115c495b23ade35ef0f68b7299afef463129bf51"


class FrameBackendUnavailable(RuntimeError):
    """Raised when an explicitly selected optional frame cannot be loaded."""


@dataclass(frozen=True)
class FrameBackendStatus:
    """Availability and provenance for an optional frame backend."""

    name: str
    available: bool
    version: str | None
    detail: str


@runtime_checkable
class CliffordFrame(Protocol):
    """Protocol for the frame in ``|psi> = C |phi>``."""

    @property
    def num_qubits(self) -> int: ...

    @property
    def backend_name(self) -> str: ...

    @property
    def revision(self) -> int: ...

    def copy(self) -> "CliffordFrame": ...

    def apply_clifford(self, operation: object) -> None:
        """Apply a physical Clifford by left composition, ``C <- U C``."""

    def pullback_pauli(self, word: QubitPauliWord) -> QubitPauliWord:
        """Return the signed word ``C^dagger P C``."""


def _require_num_qubits(num_qubits: int) -> int:
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
        raise TypeError("num_qubits must be an integer")
    if num_qubits <= 0:
        raise ValueError("num_qubits must be positive")
    return num_qubits


def _load_stim():
    try:
        return importlib.import_module("stim")
    except ModuleNotFoundError as exc:
        raise FrameBackendUnavailable(
            "Stim is required for the qubit Clifford frame; install the "
            "experimental 'gcapeps' extra"
        ) from exc


def _embedded_tableau(operation, num_qubits: int, stim):
    if not isinstance(operation, stim.Circuit):
        raise TypeError("operation must be a stim.Circuit")
    # Stim's strict default rejects measurements, reset, and noise. They are
    # instruments/mechanisms and must never be silently absorbed by the frame.
    small = operation.to_tableau()
    if len(small) > num_qubits:
        raise ValueError(
            f"Clifford width {len(small)} exceeds frame width {num_qubits}"
        )
    if len(small) == num_qubits:
        return small
    out = stim.Tableau(num_qubits)
    if len(small):
        out.append(small, list(range(len(small))))
    return out


def _word_to_stim(word: QubitPauliWord, stim):
    pauli = stim.PauliString(word.num_qubits)
    for index, code in enumerate(word.codes):
        pauli[index] = code
    return pauli * word.phase


def _word_from_stim(pauli) -> QubitPauliWord:
    return QubitPauliWord(
        tuple(int(pauli[index]) for index in range(len(pauli))),
        phase=complex(pauli.sign),
    )


class StimCliffordFrame:
    """Stim-backed all-qubit frame with explicit composition direction."""

    def __init__(self, num_qubits: int, *, tableau=None, revision: int = 0):
        self._num_qubits = _require_num_qubits(num_qubits)
        self._stim = _load_stim()
        if isinstance(revision, bool) or not isinstance(revision, int):
            raise TypeError("revision must be an integer")
        if revision < 0:
            raise ValueError("revision must be nonnegative")
        self._revision = revision
        if tableau is None:
            self._tableau = self._stim.Tableau(self._num_qubits)
        else:
            if not isinstance(tableau, self._stim.Tableau):
                raise TypeError("tableau must be a stim.Tableau")
            if len(tableau) != self._num_qubits:
                raise ValueError("tableau width does not match num_qubits")
            self._tableau = tableau.copy()

    @property
    def num_qubits(self) -> int:
        """Number of qubits represented by the frame."""

        return self._num_qubits

    @property
    def backend_name(self) -> str:
        """Pinned runtime backend identity."""

        return f"stim-{self._stim.__version__}"

    @property
    def revision(self) -> int:
        """Monotone frame mutation counter."""

        return self._revision

    def copy(self) -> "StimCliffordFrame":
        """Return an independent frame snapshot."""

        return StimCliffordFrame(
            self._num_qubits,
            tableau=self._tableau,
            revision=self._revision,
        )

    def apply_clifford(self, operation: object) -> None:
        """Apply ``operation`` as ``C <- operation * C``."""

        tableau = _embedded_tableau(
            operation,
            self._num_qubits,
            self._stim,
        )
        self._tableau = tableau * self._tableau
        self._revision += 1

    def pullback_pauli(self, word: QubitPauliWord) -> QubitPauliWord:
        """Return the exact signed pullback ``C^dagger P C``."""

        if not isinstance(word, QubitPauliWord):
            raise TypeError("word must be a QubitPauliWord")
        if word.num_qubits != self._num_qubits:
            raise ValueError("Pauli width does not match frame width")
        pauli = _word_to_stim(word, self._stim)
        pulled = pauli.before(
            self._tableau,
            targets=list(range(self._num_qubits)),
        )
        return _word_from_stim(pulled)

    def as_stim_tableau(self):
        """Return an independent Stim tableau for small-system auditing."""

        return self._tableau.copy()


def sdim_backend_status() -> FrameBackendStatus:
    """Report whether the source-inspected SDIM qubit API is available."""

    if importlib.util.find_spec("sdim") is None:
        return FrameBackendStatus(
            name="sdim",
            available=False,
            version=None,
            detail=(
                "sdim is not importable; the optional qubit bridge targets "
                f"{SDIM_SUPPORTED_VERSION}"
            ),
        )
    try:
        version = importlib.metadata.version("sdim")
    except importlib.metadata.PackageNotFoundError:
        return FrameBackendStatus(
            name="sdim",
            available=False,
            version=None,
            detail="sdim is importable but has no distribution identity",
        )
    if version != SDIM_SUPPORTED_VERSION:
        return FrameBackendStatus(
            name="sdim",
            available=False,
            version=version,
            detail=(
                f"unsupported sdim version {version}; expected "
                f"{SDIM_SUPPORTED_VERSION}"
            ),
        )
    try:
        module = importlib.import_module("sdim")
    except Exception as exc:
        return FrameBackendStatus(
            name="sdim",
            available=False,
            version=version,
            detail=(
                "sdim is installed but import failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        )
    if getattr(module, "ExtendedTableau", None) is None:
        return FrameBackendStatus(
            name="sdim",
            available=False,
            version=version,
            detail="sdim.ExtendedTableau is unavailable",
        )
    return FrameBackendStatus(
        name="sdim",
        available=True,
        version=version,
        detail=(
            "qubit-only bridge; generalized qudit and leakage semantics "
            "remain unsupported"
        ),
    )


def _sdim_generator_to_word(
    x_column: np.ndarray,
    z_column: np.ndarray,
    phase: int,
) -> QubitPauliWord:
    """Translate SDIM's ``i^p X^x Z^z`` qubit generator without sign loss."""

    x = np.asarray(x_column)
    z = np.asarray(z_column)
    if x.ndim != 1 or z.ndim != 1 or x.shape != z.shape:
        raise ValueError("SDIM X/Z columns must be equal-length vectors")
    if not np.issubdtype(x.dtype, np.integer) or not np.issubdtype(
        z.dtype, np.integer
    ):
        raise TypeError("SDIM generator columns must have integer dtype")
    x = x % 2
    z = z % 2
    codes = []
    y_count = 0
    for xb, zb in zip(x.tolist(), z.tolist(), strict=True):
        if xb == 0 and zb == 0:
            codes.append(0)
        elif xb == 1 and zb == 0:
            codes.append(1)
        elif xb == 0 and zb == 1:
            codes.append(3)
        else:
            codes.append(2)
            y_count += 1
    relative = (int(phase) - y_count) % 4
    if relative == 0:
        sign = 1.0 + 0.0j
    elif relative == 2:
        sign = -1.0 + 0.0j
    else:
        raise ValueError("SDIM generator is non-Hermitian after translation")
    return QubitPauliWord(tuple(codes), phase=sign)


class SdimCliffordFrame:
    """Optional SDIM 1.3.3 qubit frame with a signed Stim bridge.

    This class deliberately fixes ``dimension=2``. It is not a qutrit,
    leakage, or generalized prime-d GCAPEPS implementation.
    """

    def __init__(self, num_qubits: int):
        self._num_qubits = _require_num_qubits(num_qubits)
        status = sdim_backend_status()
        if not status.available:
            raise FrameBackendUnavailable(status.detail)
        self._stim = _load_stim()
        module = importlib.import_module("sdim")
        self._tableau = module.ExtendedTableau(
            num_qudits=self._num_qubits,
            dimension=2,
        )
        self._post_tableau = self._stim.Tableau(self._num_qubits)
        self._sdim_version = status.version
        self._revision = 0

    @property
    def num_qubits(self) -> int:
        """Number of qubits represented by the frame."""

        return self._num_qubits

    @property
    def backend_name(self) -> str:
        """Pinned runtime backend identity."""

        return f"sdim-{self._sdim_version}-qubit-bridge"

    @property
    def revision(self) -> int:
        """Monotone frame mutation counter."""

        return self._revision

    def copy(self) -> "SdimCliffordFrame":
        """Return an independent SDIM and post-frame snapshot."""

        out = object.__new__(SdimCliffordFrame)
        out._num_qubits = self._num_qubits
        out._stim = self._stim
        out._tableau = copy.deepcopy(self._tableau)
        out._post_tableau = self._post_tableau.copy()
        out._sdim_version = self._sdim_version
        out._revision = self._revision
        return out

    @staticmethod
    def _single(tableau, name: str, target: int) -> None:
        if name == "I":
            return
        if name == "H":
            tableau.hadamard(target)
            return
        if name == "S":
            tableau.phase(target)
            return
        if name == "S_DAG":
            tableau.phase_inv(target)
            return
        if name == "X":
            tableau.hadamard(target)
            tableau.phase(target)
            tableau.phase(target)
            tableau.hadamard(target)
            return
        if name == "Z":
            tableau.phase(target)
            tableau.phase(target)
            return
        if name == "Y":
            SdimCliffordFrame._single(tableau, "X", target)
            SdimCliffordFrame._single(tableau, "Z", target)
            return
        raise ValueError(f"unsupported SDIM single-qubit Clifford {name!r}")

    @staticmethod
    def _pair(tableau, name: str, left: int, right: int) -> None:
        if left == right:
            raise ValueError(f"{name} targets must be distinct")
        if name in ("CX", "CNOT"):
            tableau.cnot(left, right)
            return
        if name == "CZ":
            tableau.hadamard(right)
            tableau.cnot(left, right)
            tableau.hadamard(right)
            return
        if name == "SWAP":
            tableau.cnot(left, right)
            tableau.cnot(right, left)
            tableau.cnot(left, right)
            return
        raise ValueError(f"unsupported SDIM two-qubit Clifford {name!r}")

    def apply_clifford(self, operation: object) -> None:
        """Apply a frozen subset of Stim Clifford instructions through SDIM."""

        _embedded_tableau(operation, self._num_qubits, self._stim)
        candidate = copy.deepcopy(self._tableau)
        for instruction in operation.flattened():
            if not isinstance(instruction, self._stim.CircuitInstruction):
                raise TypeError(
                    "flattened Stim circuit contained a non-instruction"
                )
            name = instruction.name
            if name in ("TICK", "QUBIT_COORDS", "SHIFT_COORDS"):
                continue
            targets = instruction.targets_copy()
            if any(not target.is_qubit_target for target in targets):
                raise ValueError(
                    f"SDIM bridge rejects non-qubit targets in {name}"
                )
            qubits = [int(target.qubit_value) for target in targets]
            if any(q < 0 or q >= self._num_qubits for q in qubits):
                raise ValueError("SDIM Clifford target is outside the frame")
            if name in ("I", "H", "S", "S_DAG", "X", "Y", "Z"):
                for qubit in qubits:
                    self._single(candidate, name, qubit)
            elif name in ("CX", "CNOT", "CZ", "SWAP"):
                if len(qubits) % 2:
                    raise ValueError(f"{name} requires target pairs")
                for offset in range(0, len(qubits), 2):
                    self._pair(
                        candidate,
                        name,
                        qubits[offset],
                        qubits[offset + 1],
                    )
            else:
                raise ValueError(
                    f"Stim Clifford {name!r} has no frozen SDIM mapping"
                )
        candidate.modulo()
        self._stim_tableau_from_sdim(candidate)
        self._tableau = candidate
        self._revision += 1

    def _stim_tableau_from_sdim(self, tableau):
        xs = [
            _word_to_stim(
                _sdim_generator_to_word(
                    tableau.destab_x_block[:, index],
                    tableau.destab_z_block[:, index],
                    int(tableau.destab_phase_vector[index]),
                ),
                self._stim,
            )
            for index in range(self._num_qubits)
        ]
        zs = [
            _word_to_stim(
                _sdim_generator_to_word(
                    tableau.x_block[:, index],
                    tableau.z_block[:, index],
                    int(tableau.phase_vector[index]),
                ),
                self._stim,
            )
            for index in range(self._num_qubits)
        ]
        return self._stim.Tableau.from_conjugated_generators(xs=xs, zs=zs)

    def as_stim_tableau(self):
        """Translate SDIM generators into the common signed Stim tableau."""

        left = self._stim_tableau_from_sdim(self._tableau)
        return left * self._post_tableau

    def pullback_pauli(self, word: QubitPauliWord) -> QubitPauliWord:
        """Return the exact signed qubit pullback through the SDIM frame."""

        if not isinstance(word, QubitPauliWord):
            raise TypeError("word must be a QubitPauliWord")
        if word.num_qubits != self._num_qubits:
            raise ValueError("Pauli width does not match frame width")
        pauli = _word_to_stim(word, self._stim)
        pulled = pauli.before(
            self.as_stim_tableau(),
            targets=list(range(self._num_qubits)),
        )
        return _word_from_stim(pulled)
