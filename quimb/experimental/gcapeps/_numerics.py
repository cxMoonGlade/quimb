"""Shared numerical entry guards for the NumPy-complex128 GCAPEPS lane."""

from __future__ import annotations

import math
import numbers

import numpy as np


NUMERICAL_TOLERANCE = 1e-12
_FLOAT64 = np.dtype(np.float64)
_COMPLEX128 = np.dtype(np.complex128)


def finite_complex128_scalar(value, *, name: str) -> complex:
    """Return a finite Python complex without silently widening NumPy c64."""

    if isinstance(value, bool) or not isinstance(value, numbers.Complex):
        raise TypeError(f"{name} must be a complex scalar")
    if isinstance(value, np.inexact) and value.dtype not in (
        _FLOAT64,
        _COMPLEX128,
    ):
        raise TypeError(
            f"{name} NumPy scalar dtype must be float64 or complex128, "
            f"got {value.dtype}"
        )
    scalar = complex(value)
    if not math.isfinite(scalar.real) or not math.isfinite(scalar.imag):
        raise ValueError(f"{name} must be finite")
    return scalar


def finite_float64_scalar(value, *, name: str) -> float:
    """Return a finite Python float without silently widening NumPy f32."""

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real scalar")
    if isinstance(value, np.inexact) and value.dtype != _FLOAT64:
        raise TypeError(
            f"{name} NumPy scalar dtype must be float64, got {value.dtype}"
        )
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar
