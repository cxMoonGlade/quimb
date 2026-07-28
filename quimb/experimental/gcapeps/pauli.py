"""Backend-neutral qubit Pauli words for the experimental GCAPEPS adapter."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np

from ._numerics import finite_float64_scalar


_CDTYPE = np.dtype(np.complex128)
_PHASES = (
    1.0 + 0.0j,
    -1.0 + 0.0j,
    1.0j,
    -1.0j,
)
_LABEL_TO_CODE = {
    "I": 0,
    "_": 0,
    "X": 1,
    "Y": 2,
    "Z": 3,
}
_CODE_TO_LABEL = ("I", "X", "Y", "Z")

PAULI_MATRICES = (
    np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=_CDTYPE),
    np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=_CDTYPE),
    np.asarray([[0.0, -1.0j], [1.0j, 0.0]], dtype=_CDTYPE),
    np.asarray([[1.0, 0.0], [0.0, -1.0]], dtype=_CDTYPE),
)
for _matrix in PAULI_MATRICES:
    _matrix.setflags(write=False)


def _canonical_phase(value: complex) -> complex:
    """Return an exact Pauli phase, rejecting arbitrary complex factors."""

    if isinstance(value, bool) or not isinstance(value, numbers.Complex):
        raise TypeError("phase must be a complex scalar")
    phase = complex(value)
    if phase not in _PHASES:
        raise ValueError("phase must be one of +1, -1, +1j, or -1j")
    return phase


@dataclass(frozen=True)
class QubitPauliWord:
    """A signed qubit Pauli word independent of Stim and Quimb.

    Parameters
    ----------
    codes : tuple[int, ...]
        Per-qubit Pauli codes using ``0=I``, ``1=X``, ``2=Y``, and ``3=Z``.
    phase : complex, optional
        An exact Pauli phase in ``{+1, -1, +1j, -1j}``.
    """

    codes: tuple[int, ...]
    phase: complex = 1.0 + 0.0j

    def __post_init__(self) -> None:
        codes = tuple(self.codes)
        if not codes:
            raise ValueError("a Pauli word must contain at least one qubit")
        for code in codes:
            if isinstance(code, bool) or not isinstance(code, int):
                raise TypeError("Pauli codes must be integers")
            if code not in (0, 1, 2, 3):
                raise ValueError("Pauli codes must lie in {0, 1, 2, 3}")
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "phase", _canonical_phase(self.phase))

    @classmethod
    def identity(cls, num_qubits: int) -> "QubitPauliWord":
        """Construct the positive identity word."""

        if isinstance(num_qubits, bool) or not isinstance(num_qubits, int):
            raise TypeError("num_qubits must be an integer")
        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        return cls((0,) * num_qubits)

    @classmethod
    def from_labels(
        cls,
        labels: str,
        *,
        phase: complex = 1.0 + 0.0j,
    ) -> "QubitPauliWord":
        """Construct a word from labels such as ``"X_Z"``."""

        if not isinstance(labels, str):
            raise TypeError("labels must be a string")
        try:
            codes = tuple(_LABEL_TO_CODE[label.upper()] for label in labels)
        except KeyError as exc:
            raise ValueError(f"unknown Pauli label {exc.args[0]!r}") from exc
        return cls(codes, phase=phase)

    @property
    def num_qubits(self) -> int:
        """Number of qubits in the word."""

        return len(self.codes)

    @property
    def support(self) -> tuple[int, ...]:
        """Ordered non-identity support."""

        return tuple(index for index, code in enumerate(self.codes) if code)

    @property
    def weight(self) -> int:
        """Number of non-identity factors."""

        return len(self.support)

    @property
    def is_hermitian(self) -> bool:
        """Whether the exact signed word is Hermitian."""

        return self.phase in (1.0 + 0.0j, -1.0 + 0.0j)

    def with_phase(self, phase: complex) -> "QubitPauliWord":
        """Return the same Pauli body with a replacement phase."""

        return QubitPauliWord(self.codes, phase=phase)

    def __str__(self) -> str:
        if self.phase == 1.0:
            prefix = "+"
        elif self.phase == -1.0:
            prefix = "-"
        elif self.phase == 1.0j:
            prefix = "+i"
        else:
            prefix = "-i"
        return prefix + "".join(_CODE_TO_LABEL[code] for code in self.codes)


def local_pauli_matrix(word: QubitPauliWord) -> np.ndarray:
    """Materialize the signed Pauli body on its non-identity support.

    Identity sites outside the support are omitted. The support ordering is
    ascending qubit order and therefore matches
    :attr:`QubitPauliWord.support`.
    """

    if not isinstance(word, QubitPauliWord):
        raise TypeError("word must be a QubitPauliWord")
    out = np.asarray([[1.0 + 0.0j]], dtype=_CDTYPE)
    for qubit in word.support:
        out = np.kron(out, PAULI_MATRICES[word.codes[qubit]])
    out = np.asarray(word.phase * out, dtype=_CDTYPE)
    return out


def local_pauli_rotation_matrix(
    word: QubitPauliWord,
    angle_radians: float,
) -> np.ndarray:
    """Return ``exp(-i angle * word / 2)`` on the word support.

    Parameters
    ----------
    word : QubitPauliWord
        A Hermitian signed Pauli word.
    angle_radians : float
        The physical rotation angle.
    """

    if not isinstance(word, QubitPauliWord):
        raise TypeError("word must be a QubitPauliWord")
    if not word.is_hermitian:
        raise ValueError("Pauli rotations require a Hermitian signed word")
    angle = finite_float64_scalar(
        angle_radians,
        name="angle_radians",
    )
    dimension = 1 << word.weight
    identity = np.eye(dimension, dtype=_CDTYPE)
    body = local_pauli_matrix(word)
    return np.asarray(
        math.cos(0.5 * angle) * identity
        - 1.0j * math.sin(0.5 * angle) * body,
        dtype=_CDTYPE,
    )
