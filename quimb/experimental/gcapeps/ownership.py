"""Synchronous logical-ownership sampling for the experimental carrier.

The callback receives live, privately owned roots. It must inspect them
synchronously, return ``None``, and must not retain any root after returning.
This seam records explicit logical ownership transitions only; it is separate
from timing and does not attempt to measure allocator or process memory.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, replace

_OWNERSHIP_EVENTS = frozenset(("acquire", "sample", "release"))
_OWNERSHIP_SCHEMA = "quimb.experimental.gcapeps.ownership_event.v1"


def _require_nonempty_string(value, *, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value:
        raise ValueError(f"{name} must be nonempty")
    return value


def _require_optional_nonnegative_integer(value, *, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer or None")
    checked = int(value)
    if checked < 0:
        raise ValueError(f"{name} must be nonnegative")
    return checked


@dataclass(frozen=True)
class OwnershipEventMetadata:
    """Frozen description paired positionally with a live roots tuple."""

    scope: str
    checkpoint: str
    root_roles: tuple[str, ...]
    transition_roles: tuple[str, ...] = ()
    evidence_only: bool = False
    construction_epoch: int | None = None
    split_index: int | None = None
    schema: str = _OWNERSHIP_SCHEMA

    def __post_init__(self):
        schema = _require_nonempty_string(self.schema, name="schema")
        if schema != _OWNERSHIP_SCHEMA:
            raise ValueError("unknown ownership metadata schema")
        scope = _require_nonempty_string(self.scope, name="scope")
        checkpoint = _require_nonempty_string(
            self.checkpoint,
            name="checkpoint",
        )
        roles = tuple(
            _require_nonempty_string(role, name="root_role")
            for role in tuple(self.root_roles)
        )
        if len(set(roles)) != len(roles):
            raise ValueError("root_roles must be unique")
        transitions = tuple(
            _require_nonempty_string(role, name="transition_role")
            for role in tuple(self.transition_roles)
        )
        if len(set(transitions)) != len(transitions):
            raise ValueError("transition_roles must be unique")
        if not isinstance(self.evidence_only, bool):
            raise TypeError("evidence_only must be a bool")
        epoch = _require_optional_nonnegative_integer(
            self.construction_epoch,
            name="construction_epoch",
        )
        split = _require_optional_nonnegative_integer(
            self.split_index,
            name="split_index",
        )
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "checkpoint", checkpoint)
        object.__setattr__(self, "root_roles", roles)
        object.__setattr__(self, "transition_roles", transitions)
        object.__setattr__(self, "construction_epoch", epoch)
        object.__setattr__(self, "split_index", split)


def _require_optional_ownership_callback(callback):
    """Fail closed before allocating an instrumented candidate."""

    if callback is not None and not callable(callback):
        raise TypeError("ownership_callback must be callable or None")


def _emit_ownership_event(
    callback,
    event,
    roots,
    *,
    scope,
    checkpoint,
    root_roles,
    transition_roles=(),
    evidence_only=False,
    construction_epoch=None,
    split_index=None,
):
    """Synchronously expose live roots without creating retained snapshots."""

    if event not in _OWNERSHIP_EVENTS:
        raise ValueError("unknown ownership lifecycle event")
    frozen_roots = tuple(roots)
    metadata = OwnershipEventMetadata(
        scope=scope,
        checkpoint=checkpoint,
        root_roles=tuple(root_roles),
        transition_roles=tuple(transition_roles),
        evidence_only=evidence_only,
        construction_epoch=construction_epoch,
        split_index=split_index,
    )
    if len(frozen_roots) != len(metadata.root_roles):
        raise ValueError("ownership roots and root_roles differ in length")
    result = callback(event, frozen_roots, metadata)
    if result is not None:
        raise TypeError("ownership_callback must return None")


def _prepend_ownership_context(
    callback,
    *,
    roots,
    root_roles,
    scope_prefix,
):
    """Wrap an inner callback with persistent outer ownership roots."""

    frozen_roots = tuple(roots)
    frozen_roles = tuple(root_roles)
    if len(frozen_roots) != len(frozen_roles):
        raise ValueError("ownership context roots and roles differ in length")

    def wrapped(event, inner_roots, metadata):
        combined_roots = frozen_roots + tuple(inner_roots)
        combined_roles = frozen_roles + metadata.root_roles
        result = callback(
            event,
            combined_roots,
            replace(
                metadata,
                scope=f"{scope_prefix}/{metadata.scope}",
                root_roles=combined_roles,
            ),
        )
        if result is not None:
            raise TypeError("ownership_callback must return None")

    return wrapped
