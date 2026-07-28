"""Strict exact-small state metrics for experimental GCAPEPS reports.

This module is deliberately separate from the carrier. It compares complete
dense vectors supplied by a caller; it does not construct a reference, certify
that the declared reference is independent, or turn a numerical value into an
acceptance verdict.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import numpy as np

from ._numerics import NUMERICAL_TOLERANCE


_COMPLEX128 = np.dtype(np.complex128)


@dataclass(frozen=True)
class ExactStateMetrics:
    """Serializable metrics over two complete complex128 state vectors."""

    coordinate: str
    reference_identity: str
    candidate_identity: str
    vector_length: int
    reference_sha256: str
    candidate_sha256: str
    reference_norm: float
    candidate_norm: float
    maximum_amplitude_error: float
    relative_norm_error: float
    normalized_squared_fidelity: float
    fidelity_roundoff_correction: float
    numerical_tolerance: float = NUMERICAL_TOLERANCE
    precision_dtype: str = "complex128"
    epistemic_class: str = "numerical_only_exact_small_diagnostic"
    acceptance_band: None = None

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-compatible value record without adding a verdict."""

        return asdict(self)


def _require_identity(value, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _require_state_vector(value, *, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if value.dtype != _COMPLEX128:
        raise TypeError(f"{name} dtype must be complex128, got {value.dtype}")
    if value.ndim != 1 or value.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains a non-finite value")
    return value


def _vector_sha256(vector: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(b"gcapeps-complete-state-vector-v1\0")
    digest.update(str(vector.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(vector.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(vector.tobytes(order="C"))
    return digest.hexdigest()


def _stable_norm_and_unit(vector: np.ndarray) -> tuple[float, np.ndarray | None]:
    """Compute norm and unit vector without dividing by an extreme norm."""

    scale = max(
        float(np.max(np.abs(vector.real))),
        float(np.max(np.abs(vector.imag))),
    )
    if scale == 0.0:
        return 0.0, None
    scaled = (vector.real / scale) + 1.0j * (vector.imag / scale)
    scaled_norm = float(np.sqrt(np.sum(np.abs(scaled) ** 2)))
    return scale * scaled_norm, scaled / scaled_norm


def evaluate_exact_state_metrics(
    *,
    reference: np.ndarray,
    candidate: np.ndarray,
    coordinate: str,
    reference_identity: str,
    candidate_identity: str,
) -> ExactStateMetrics:
    """Compare complete vectors without casting, normalization, or phase fit.

    ``maximum_amplitude_error`` is coordinate- and global-phase-sensitive.
    ``normalized_squared_fidelity`` is scale- and global-phase-insensitive, so
    it is always accompanied by the separate norm and amplitude diagnostics.
    The caller-declared identities are provenance labels, not proof that the
    reference is independent.
    """

    checked_reference = _require_state_vector(reference, name="reference")
    checked_candidate = _require_state_vector(candidate, name="candidate")
    if checked_reference.shape != checked_candidate.shape:
        raise ValueError("reference and candidate vector shapes must match")
    checked_coordinate = _require_identity(coordinate, name="coordinate")
    checked_reference_identity = _require_identity(
        reference_identity,
        name="reference_identity",
    )
    checked_candidate_identity = _require_identity(
        candidate_identity,
        name="candidate_identity",
    )

    reference_norm, reference_unit = _stable_norm_and_unit(checked_reference)
    candidate_norm, candidate_unit = _stable_norm_and_unit(checked_candidate)
    if not math.isfinite(reference_norm) or reference_norm <= 0.0:
        raise ValueError("reference norm must be finite and strictly positive")
    if not math.isfinite(candidate_norm) or candidate_norm <= 0.0:
        raise ValueError("candidate norm must be finite and strictly positive")
    if reference_unit is None or candidate_unit is None:
        raise ValueError("state-vector normalization failed")

    maximum_amplitude_error = float(
        np.max(np.abs(checked_candidate - checked_reference))
    )
    relative_norm_error = abs(candidate_norm - reference_norm) / max(
        reference_norm,
        NUMERICAL_TOLERANCE,
    )
    normalized_overlap = np.vdot(reference_unit, candidate_unit)
    raw_fidelity = float(abs(normalized_overlap) ** 2)
    if raw_fidelity < -NUMERICAL_TOLERANCE or raw_fidelity > (
        1.0 + NUMERICAL_TOLERANCE
    ):
        raise ValueError("normalized squared fidelity lies outside [0, 1]")
    normalized_squared_fidelity = min(1.0, max(0.0, raw_fidelity))
    fidelity_roundoff_correction = (
        normalized_squared_fidelity - raw_fidelity
    )
    if not all(
        math.isfinite(value)
        for value in (
            maximum_amplitude_error,
            relative_norm_error,
            normalized_squared_fidelity,
            fidelity_roundoff_correction,
        )
    ):
        raise ValueError("exact-state metric evaluation produced non-finite data")

    return ExactStateMetrics(
        coordinate=checked_coordinate,
        reference_identity=checked_reference_identity,
        candidate_identity=checked_candidate_identity,
        vector_length=int(checked_reference.size),
        reference_sha256=_vector_sha256(checked_reference),
        candidate_sha256=_vector_sha256(checked_candidate),
        reference_norm=reference_norm,
        candidate_norm=candidate_norm,
        maximum_amplitude_error=maximum_amplitude_error,
        relative_norm_error=relative_norm_error,
        normalized_squared_fidelity=normalized_squared_fidelity,
        fidelity_roundoff_correction=fidelity_roundoff_correction,
    )
