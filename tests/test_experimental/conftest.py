from pathlib import Path

import pytest

REQUIRED_GCAPEPS_THEOREM_CLAUSES = frozenset(
    {
        "lemma3_operator_equality",
        "lemma3_rank1",
        "lemma3_repair1",
        "lemma3_repair2",
        "lemma3_repair3",
        "lemma3_tree_validity",
        "lemma3_eq9",
        "lemma4_eq11",
        "theorem1_eq13",
        "corollary1_eq16",
        "corollary2_eq17",
    }
)

REQUIRED_GCAPEPS_FULL_BASIS_CLAUSES = frozenset(
    {
        "lemma3_operator_equality",
        "lemma3_repair1_routing_common_factor",
        "lemma3_repair1_outside_tree_common_factor",
        "lemma3_repair2",
        "lemma3_repair3",
    }
)

_COLLECTION_FILTER_FLAGS = frozenset(
    {
        "-k",
        "--keyword",
        "-m",
        "--markexpr",
        "--lf",
        "--last-failed",
        "--ff",
        "--failed-first",
        "--nf",
        "--new-first",
        "--sw",
        "--stepwise",
        "--stepwise-skip",
        "--ignore",
        "--ignore-glob",
        "--deselect",
    }
)
_COLLECTION_FILTER_PREFIXES = (
    "-k",
    "--keyword=",
    "-m",
    "--markexpr=",
    "--ignore=",
    "--ignore-glob=",
    "--deselect=",
)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gcapeps_clause(name): theorem clause witnessed by a GCAPEPS test",
    )
    config.addinivalue_line(
        "markers",
        "gcapeps_full_basis_clause(name): theorem clause witnessed by an "
        "exhaustive exact-small computational-basis operator reconstruction",
    )


def _requests_complete_experimental_collection(config) -> bool:
    invocation_args = tuple(
        str(value) for value in config.invocation_params.args
    )
    if any(value in _COLLECTION_FILTER_FLAGS for value in invocation_args):
        return False
    if any(
        value.startswith(_COLLECTION_FILTER_PREFIXES)
        for value in invocation_args
    ):
        return False

    root = Path(str(config.rootpath)).resolve()
    complete_roots = {
        root,
        root / "tests",
        root / "tests" / "test_experimental",
    }
    positional = tuple(
        str(value)
        for value in config.invocation_params.args
        if not str(value).startswith("-")
    )
    if not positional:
        return True
    for value in positional:
        raw_path = value.split("::", 1)[0]
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        if path.resolve() in complete_roots:
            return True
    return False


def pytest_collection_modifyitems(config, items):
    observed = set()
    for item in items:
        for marker in item.iter_markers("gcapeps_clause"):
            if len(marker.args) != 1 or marker.kwargs:
                raise pytest.UsageError(
                    "gcapeps_clause requires exactly one positional clause name"
                )
            clause = marker.args[0]
            if not isinstance(clause, str) or not clause:
                raise pytest.UsageError(
                    "gcapeps_clause name must be a nonempty string"
                )
            observed.add(clause)

    unknown = observed - REQUIRED_GCAPEPS_THEOREM_CLAUSES
    if unknown:
        raise pytest.UsageError(
            "unknown GCAPEPS theorem clause marker(s): "
            + ", ".join(sorted(unknown))
        )

    full_basis_observed = set()
    for item in items:
        for marker in item.iter_markers("gcapeps_full_basis_clause"):
            if len(marker.args) != 1 or marker.kwargs:
                raise pytest.UsageError(
                    "gcapeps_full_basis_clause requires exactly one "
                    "positional clause name"
                )
            clause = marker.args[0]
            if not isinstance(clause, str) or not clause:
                raise pytest.UsageError(
                    "gcapeps_full_basis_clause name must be a nonempty string"
                )
            full_basis_observed.add(clause)

    full_basis_unknown = (
        full_basis_observed - REQUIRED_GCAPEPS_FULL_BASIS_CLAUSES
    )
    if full_basis_unknown:
        raise pytest.UsageError(
            "unknown GCAPEPS full-basis clause marker(s): "
            + ", ".join(sorted(full_basis_unknown))
        )

    if not _requests_complete_experimental_collection(config):
        return
    missing = REQUIRED_GCAPEPS_THEOREM_CLAUSES - observed
    if missing:
        raise pytest.UsageError(
            "GCAPEPS theorem clause(s) have no collected witness: "
            + ", ".join(sorted(missing))
        )
    full_basis_missing = (
        REQUIRED_GCAPEPS_FULL_BASIS_CLAUSES - full_basis_observed
    )
    if full_basis_missing:
        raise pytest.UsageError(
            "GCAPEPS full-basis clause(s) have no collected witness: "
            + ", ".join(sorted(full_basis_missing))
        )
