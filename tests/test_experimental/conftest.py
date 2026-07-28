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


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gcapeps_clause(name): theorem clause witnessed by a GCAPEPS test",
    )


def _requests_complete_experimental_collection(config) -> bool:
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
    if not _requests_complete_experimental_collection(config):
        return
    missing = REQUIRED_GCAPEPS_THEOREM_CLAUSES - observed
    if missing:
        raise pytest.UsageError(
            "GCAPEPS theorem clause(s) have no collected witness: "
            + ", ".join(sorted(missing))
        )
