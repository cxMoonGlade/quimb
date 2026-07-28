"""Coherent qubit-Pauli operator sums for the GCAPEPS carrier."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._numerics import finite_complex128_scalar, finite_float64_scalar
from .pauli import PAULI_MATRICES, QubitPauliWord


class StructuralZeroOperator(ValueError):
    """Raised when canonical Pauli terms cancel to the exact zero operator."""


def _finite_complex(value: complex, *, name: str) -> complex:
    return finite_complex128_scalar(value, name=name)


@dataclass(frozen=True)
class CoherentPauliTerm:
    """One complex amplitude multiplying one signed Pauli word."""

    coefficient: complex
    word: QubitPauliWord

    def __post_init__(self) -> None:
        coefficient = _finite_complex(
            self.coefficient,
            name="coefficient",
        )
        if not isinstance(self.word, QubitPauliWord):
            raise TypeError("word must be a QubitPauliWord")
        object.__setattr__(self, "coefficient", coefficient)


@dataclass(frozen=True)
class CoherentPauliSum:
    """A coherent sum whose terms are never sampled or applied sequentially.

    Duplicate Pauli bodies are combined algebraically after each word phase is
    absorbed once into its coefficient. Only coefficients exactly equal to
    zero are removed; no floating threshold defines a structural zero.
    """

    terms: tuple[CoherentPauliTerm, ...]

    def __post_init__(self) -> None:
        terms = tuple(self.terms)
        if not terms:
            raise ValueError("a coherent Pauli sum needs at least one term")
        if any(not isinstance(term, CoherentPauliTerm) for term in terms):
            raise TypeError("terms must contain only CoherentPauliTerm values")
        widths = {term.word.num_qubits for term in terms}
        if len(widths) != 1:
            raise ValueError("all Pauli words must have the same width")
        object.__setattr__(self, "terms", terms)

    @classmethod
    def pauli_rotation(
        cls,
        word: QubitPauliWord,
        angle_radians: float,
    ) -> "CoherentPauliSum":
        """Construct ``cos(theta/2) I - i sin(theta/2) word``."""

        if not isinstance(word, QubitPauliWord):
            raise TypeError("word must be a QubitPauliWord")
        if not word.is_hermitian:
            raise ValueError("Pauli rotations require a Hermitian signed word")
        angle = finite_float64_scalar(
            angle_radians,
            name="angle_radians",
        )
        return cls(
            (
                CoherentPauliTerm(
                    math.cos(0.5 * angle),
                    QubitPauliWord.identity(word.num_qubits),
                ),
                CoherentPauliTerm(
                    -1.0j * math.sin(0.5 * angle),
                    word,
                ),
            )
        )

    @property
    def num_qubits(self) -> int:
        """Common Pauli-word width."""

        return self.terms[0].word.num_qubits

    @property
    def declared_term_count(self) -> int:
        """Number of terms supplied before exact canonicalization."""

        return len(self.terms)

    @property
    def canonical_terms(self) -> tuple[CoherentPauliTerm, ...]:
        """Nonzero phase-free terms after exact duplicate-body collection."""

        grouped: dict[tuple[int, ...], list[complex]] = {}
        for term in self.terms:
            codes = term.word.codes
            effective = term.coefficient * term.word.phase
            grouped.setdefault(codes, []).append(effective)
        coefficients = {
            codes: complex(
                math.fsum(value.real for value in values),
                math.fsum(value.imag for value in values),
            )
            for codes, values in grouped.items()
        }
        return tuple(
            CoherentPauliTerm(
                coefficient,
                QubitPauliWord(codes),
            )
            for codes, coefficient in coefficients.items()
            if coefficient != 0.0j
        )

    @property
    def active_term_count(self) -> int:
        """Number of exact nonzero canonical Pauli terms."""

        return len(self.canonical_terms)

    @property
    def is_structural_zero(self) -> bool:
        """Whether exact term collection gives the zero operator."""

        return self.active_term_count == 0

    @property
    def union_support(self) -> tuple[int, ...]:
        """Safe union of nonidentity support over canonical terms."""

        support = {
            qubit
            for term in self.canonical_terms
            for qubit in term.word.support
        }
        return tuple(sorted(support))

    @property
    def dependence_set(self) -> tuple[int, ...]:
        """Sites whose local Pauli body differs between canonical terms."""

        terms = self.canonical_terms
        if not terms:
            return ()
        return tuple(
            qubit
            for qubit in range(self.num_qubits)
            if len({term.word.codes[qubit] for term in terms}) > 1
        )

    def require_nonzero(self) -> tuple[CoherentPauliTerm, ...]:
        """Return canonical terms or fail before any carrier mutation."""

        terms = self.canonical_terms
        if not terms:
            raise StructuralZeroOperator(
                "coherent Pauli terms cancel to the exact zero operator"
            )
        return terms

    def to_dense(self, *, max_qubits: int = 10) -> np.ndarray:
        """Materialize a guarded dense operator for exact-small diagnostics."""

        if isinstance(max_qubits, bool) or not isinstance(max_qubits, int):
            raise TypeError("max_qubits must be an integer")
        if self.num_qubits > max_qubits:
            raise ValueError(
                f"dense operator guard {max_qubits} < {self.num_qubits}"
            )
        dimension = 1 << self.num_qubits
        out = np.zeros((dimension, dimension), dtype=np.complex128)
        for term in self.require_nonzero():
            body = np.asarray([[1.0 + 0.0j]], dtype=np.complex128)
            for code in term.word.codes:
                body = np.kron(body, PAULI_MATRICES[code])
            out += term.coefficient * body
        return out
