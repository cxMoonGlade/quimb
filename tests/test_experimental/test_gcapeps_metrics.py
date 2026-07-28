import math

import numpy as np
import pytest

from quimb.experimental.gcapeps import evaluate_exact_state_metrics


def _evaluate(reference, candidate):
    return evaluate_exact_state_metrics(
        reference=reference,
        candidate=candidate,
        coordinate="little-endian computational basis; qubit order (0, 1)",
        reference_identity="independent-numpy-oracle-v1",
        candidate_identity="gcapeps-test-candidate-v1",
    )


def test_exact_state_metrics_record_identity_values_and_hashes():
    reference = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    result = _evaluate(reference, reference.copy())

    assert result.vector_length == 4
    assert result.reference_sha256 == result.candidate_sha256
    assert result.reference_norm == 1.0
    assert result.candidate_norm == 1.0
    assert result.maximum_amplitude_error == 0.0
    assert result.relative_norm_error == 0.0
    assert result.normalized_squared_fidelity == 1.0
    assert result.fidelity_roundoff_correction == 0.0
    assert result.precision_dtype == "complex128"
    assert result.epistemic_class == "numerical_only_exact_small_diagnostic"
    assert result.acceptance_band is None
    assert result.as_dict()["coordinate"] == result.coordinate


def test_fidelity_cannot_hide_global_phase_or_norm_error():
    reference = np.asarray([1.0, 0.0], dtype=np.complex128)

    phase_result = _evaluate(reference, 1.0j * reference)
    assert phase_result.normalized_squared_fidelity == pytest.approx(1.0)
    assert phase_result.relative_norm_error == 0.0
    assert phase_result.maximum_amplitude_error == pytest.approx(np.sqrt(2.0))

    scale_result = _evaluate(reference, 2.0 * reference)
    assert scale_result.normalized_squared_fidelity == pytest.approx(1.0)
    assert scale_result.relative_norm_error == pytest.approx(1.0)
    assert scale_result.maximum_amplitude_error == pytest.approx(1.0)


def test_orthogonal_vectors_have_zero_fidelity_and_visible_amplitude_error():
    reference = np.asarray([1.0, 0.0], dtype=np.complex128)
    candidate = np.asarray([0.0, 1.0], dtype=np.complex128)

    result = _evaluate(reference, candidate)

    assert result.normalized_squared_fidelity == 0.0
    assert result.relative_norm_error == 0.0
    assert result.maximum_amplitude_error == 1.0
    assert result.reference_sha256 != result.candidate_sha256


def test_nontrivial_fidelity_uses_the_normalized_squared_definition():
    reference = np.asarray([1.0, 0.0], dtype=np.complex128)
    candidate = np.asarray([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)

    result = _evaluate(reference, candidate)

    assert result.normalized_squared_fidelity == pytest.approx(0.5)


@pytest.mark.parametrize("scale", (1e308, 1e-308))
def test_exact_state_metrics_use_a_scaled_norm_across_dynamic_range(scale):
    vector = np.asarray([scale, scale], dtype=np.complex128)

    result = _evaluate(vector, vector.copy())

    assert result.reference_norm / scale == pytest.approx(np.sqrt(2.0))
    assert result.candidate_norm / scale == pytest.approx(np.sqrt(2.0))
    assert result.maximum_amplitude_error == 0.0
    assert result.relative_norm_error == 0.0
    assert result.normalized_squared_fidelity == pytest.approx(1.0, abs=1e-12)


def test_fidelity_roundoff_is_bounded_and_recorded():
    rng = np.random.default_rng(20260728)
    vector = (
        rng.normal(size=1000) + 1.0j * rng.normal(size=1000)
    ).astype(np.complex128)

    result = _evaluate(vector, vector.copy())

    assert 0.0 <= result.normalized_squared_fidelity <= 1.0
    assert abs(result.fidelity_roundoff_correction) <= result.numerical_tolerance


def test_fidelity_accepts_the_smallest_nonzero_complex128_scale():
    smallest = np.nextafter(np.float64(0.0), np.float64(1.0))
    vector = np.asarray([smallest, smallest], dtype=np.complex128)

    result = _evaluate(vector, vector.copy())

    assert math.isfinite(result.reference_norm)
    assert result.reference_norm > 0.0
    assert result.candidate_norm == result.reference_norm
    assert result.normalized_squared_fidelity == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("reference", "candidate", "error"),
    (
        (
            np.asarray([1.0], dtype=np.complex64),
            np.asarray([1.0], dtype=np.complex128),
            TypeError,
        ),
        (
            np.asarray([1.0], dtype=np.complex128),
            np.asarray([1.0], dtype=np.float64),
            TypeError,
        ),
        (
            np.asarray([[1.0]], dtype=np.complex128),
            np.asarray([[1.0]], dtype=np.complex128),
            ValueError,
        ),
        (
            np.asarray([1.0, 0.0], dtype=np.complex128),
            np.asarray([1.0], dtype=np.complex128),
            ValueError,
        ),
        (
            np.asarray([0.0], dtype=np.complex128),
            np.asarray([1.0], dtype=np.complex128),
            ValueError,
        ),
        (
            np.asarray([1.0], dtype=np.complex128),
            np.asarray([np.nan], dtype=np.complex128),
            ValueError,
        ),
    ),
)
def test_exact_state_metrics_fail_closed_without_casting(
    reference,
    candidate,
    error,
):
    reference_before = reference.copy()
    candidate_before = candidate.copy()

    with pytest.raises(error):
        _evaluate(reference, candidate)

    assert np.array_equal(reference, reference_before, equal_nan=True)
    assert np.array_equal(candidate, candidate_before, equal_nan=True)


def test_exact_state_metrics_require_explicit_provenance_labels():
    vector = np.asarray([1.0], dtype=np.complex128)

    with pytest.raises(ValueError, match="coordinate"):
        evaluate_exact_state_metrics(
            reference=vector,
            candidate=vector,
            coordinate="",
            reference_identity="reference",
            candidate_identity="candidate",
        )
