"""Deterministic connected-tree routing for coherent GCAPEPS operators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


class RoutingError(ValueError):
    """Raised when the requested dependence set cannot be routed."""


@dataclass(frozen=True)
class RoutedTree:
    """One deterministic tree connecting a set of dependent sites."""

    root: object
    terminals: tuple[object, ...]
    vertices: tuple[object, ...]
    edges: tuple[tuple[object, object], ...]


def deterministic_routing_tree(
    *,
    sites,
    graph_edges,
    terminals,
) -> RoutedTree:
    """Connect terminals by deterministic shortest paths without adding cycles.

    ``sites`` defines the total ordering. Starting at the first terminal, each
    later terminal is joined to the existing tree by a breadth-first search
    whose neighbor order follows that site ordering. Search stops at the first
    existing tree vertex.
    """

    ordered_sites = tuple(sites)
    if not ordered_sites:
        raise RoutingError("routing graph must contain at least one site")
    if len(set(ordered_sites)) != len(ordered_sites):
        raise RoutingError("routing sites must be unique")
    rank = {site: index for index, site in enumerate(ordered_sites)}

    adjacency = {site: set() for site in ordered_sites}
    seen_edges = set()
    for raw_edge in graph_edges:
        edge = tuple(raw_edge)
        if len(edge) != 2:
            raise RoutingError("every graph edge must have two endpoints")
        left, right = edge
        if left not in rank or right not in rank:
            raise RoutingError("graph edge endpoint is not a routing site")
        if left == right:
            raise RoutingError("routing graph cannot contain a self-edge")
        key = frozenset((left, right))
        if key in seen_edges:
            raise RoutingError("routing graph contains a duplicate edge")
        seen_edges.add(key)
        adjacency[left].add(right)
        adjacency[right].add(left)

    raw_terminals = tuple(terminals)
    if any(site not in rank for site in raw_terminals):
        raise RoutingError("terminal is not present in the routing graph")
    ordered_terminals = tuple(
        sorted(set(raw_terminals), key=rank.__getitem__)
    )
    if not ordered_terminals:
        root = ordered_sites[0]
        return RoutedTree(
            root=root,
            terminals=(),
            vertices=(root,),
            edges=(),
        )

    root = ordered_terminals[0]
    tree_vertices = {root}
    tree_edges = set()
    for terminal in ordered_terminals[1:]:
        if terminal in tree_vertices:
            continue
        queue = deque((terminal,))
        parent = {terminal: None}
        target = None
        while queue:
            current = queue.popleft()
            if current in tree_vertices:
                target = current
                break
            for neighbor in sorted(
                adjacency[current],
                key=rank.__getitem__,
            ):
                if neighbor not in parent:
                    parent[neighbor] = current
                    queue.append(neighbor)
        if target is None:
            raise RoutingError(
                "dependent sites do not lie in one connected graph component"
            )

        current = target
        path = [current]
        while current != terminal:
            current = parent[current]
            path.append(current)
        for left, right in zip(path, path[1:]):
            edge = (
                (left, right)
                if rank[left] < rank[right]
                else (right, left)
            )
            tree_edges.add(edge)
            tree_vertices.add(left)
            tree_vertices.add(right)

    return RoutedTree(
        root=root,
        terminals=ordered_terminals,
        vertices=tuple(sorted(tree_vertices, key=rank.__getitem__)),
        edges=tuple(
            sorted(
                tree_edges,
                key=lambda edge: (rank[edge[0]], rank[edge[1]]),
            )
        ),
    )
