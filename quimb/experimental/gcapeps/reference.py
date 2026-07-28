"""Debug-only exact references for the experimental GCAPEPS carrier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coherent import CoherentPauliSum
from .pauli import PAULI_MATRICES


@dataclass(frozen=True)
class GlobalDirectSumReference:
    """A correct but globally bond-inflating algebraic PEPS sum."""

    state: object
    declared_term_count: int
    active_term_count: int
    edge_dimensions: tuple[tuple[tuple[object, object], int], ...]

    def state_vector(
        self,
        *,
        site_order,
        optimize="auto-hq",
    ) -> np.ndarray:
        """Contract without normalizing or dropping the complex phase."""

        physical = tuple(
            self.state.site_ind(site) for site in tuple(site_order)
        )
        return np.asarray(
            self.state.to_dense(
                physical,
                to_qarray=False,
                to_ket=False,
                optimize=optimize,
            )
        ).reshape(-1)


def build_global_direct_sum_reference(
    *,
    absorbed_psi,
    operator: CoherentPauliSum,
    site_order,
) -> GlobalDirectSumReference:
    """Apply each product term separately, then use Quimb's global TN sum.

    This is deliberately not a production fallback. It exists to show that a
    dense-correct global direct sum grows off-tree bonds, unlike the routed
    construction.
    """

    if not isinstance(operator, CoherentPauliSum):
        raise TypeError("operator must be a CoherentPauliSum")
    sites = tuple(site_order)
    if operator.num_qubits != len(sites):
        raise ValueError("operator width does not match site_order")
    if set(sites) != set(absorbed_psi.sites):
        raise ValueError("site_order does not match the reference PEPS")
    canonical_terms = operator.require_nonzero()

    summed = None
    for term in canonical_terms:
        term_state = absorbed_psi.copy(deep=True)
        for qubit, site in enumerate(sites):
            code = term.word.codes[qubit]
            if code:
                term_state.gate_(
                    PAULI_MATRICES[code],
                    site,
                    contract=True,
                )
        root = term_state[sites[0]]
        root.modify(apply=lambda data, c=term.coefficient: c * data)
        summed = term_state if summed is None else summed + term_state

    site_rank = {site: qubit for qubit, site in enumerate(sites)}
    edge_dimensions = []
    for left, right in summed.gen_bond_coos():
        edge = (
            (left, right)
            if site_rank[left] < site_rank[right]
            else (right, left)
        )
        edge_dimensions.append((edge, int(summed.bond_size(*edge))))
    edge_dimensions.sort(
        key=lambda item: (
            site_rank[item[0][0]],
            site_rank[item[0][1]],
        )
    )
    return GlobalDirectSumReference(
        state=summed,
        declared_term_count=operator.declared_term_count,
        active_term_count=len(canonical_terms),
        edge_dimensions=tuple(edge_dimensions),
    )
