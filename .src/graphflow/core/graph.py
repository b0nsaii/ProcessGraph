"""Generic weighted directed acyclic graph of activity types.

The graph is shared by the generation and the analysis side; it carries no
knowledge about how data is produced.

Edge-weight semantics ("unit flow")
-----------------------------------
A single flow (one project) is pushed as one unit of mass from the start node
to the end node. At a fork the mass is split evenly over all outgoing edges,
at a join the incoming masses add up again. Hence every cut through the graph
sums to 1 and a mixture of flows is a plain linear combination of graphs::

    overall = A * graph_I + B * graph_II        (A + B = 1)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from graphlib import CycleError, TopologicalSorter

Edge = tuple[str, str]

OCCURRENCE_SEP = "#"


def occurrence_key(activity: str, occurrence: int) -> str:
    """Node key of the k-th occurrence of an activity in one flow.

    The first occurrence keeps the plain activity name, repetitions (rework)
    become ``activity#2``, ``activity#3``, ...
    """
    return activity if occurrence == 1 else f"{activity}{OCCURRENCE_SEP}{occurrence}"


def base_activity(node: str) -> str:
    return node.partition(OCCURRENCE_SEP)[0]


def occurrence(node: str) -> int:
    _, sep, k = node.partition(OCCURRENCE_SEP)
    return int(k) if sep else 1


class ProcessGraph:
    """A directed acyclic graph with float edge weights."""

    def __init__(
        self,
        edges: Mapping[Edge, float] | Iterable[Edge] = (),
        nodes: Iterable[str] = (),
    ) -> None:
        self._nodes: dict[str, None] = {}
        self._edges: dict[Edge, float] = {}
        for node in nodes:
            self.add_node(node)
        if isinstance(edges, Mapping):
            for (source, target), weight in edges.items():
                self.add_edge(source, target, weight)
        else:
            for source, target in edges:
                self.add_edge(source, target)

    # ------------------------------------------------------------------ build
    def add_node(self, node: str) -> None:
        self._nodes.setdefault(node, None)

    def add_edge(self, source: str, target: str, weight: float = 1.0) -> None:
        if source == target:
            raise ValueError(f"Self loop on '{source}' is not allowed in a DAG")
        self.add_node(source)
        self.add_node(target)
        self._edges[(source, target)] = float(weight)

    # ----------------------------------------------------------------- access
    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(self._nodes)

    @property
    def edges(self) -> dict[Edge, float]:
        return dict(self._edges)

    @property
    def structure(self) -> frozenset[Edge]:
        """Unweighted edge set, usable as a hashable topology signature."""
        return frozenset(self._edges)

    def weight(self, source: str, target: str) -> float:
        return self._edges.get((source, target), 0.0)

    def predecessors(self, node: str) -> tuple[str, ...]:
        return tuple(s for (s, t) in self._edges if t == node)

    def successors(self, node: str) -> tuple[str, ...]:
        return tuple(t for (s, t) in self._edges if s == node)

    def sources(self) -> tuple[str, ...]:
        return tuple(n for n in self._nodes if not self.predecessors(n))

    def sinks(self) -> tuple[str, ...]:
        return tuple(n for n in self._nodes if not self.successors(n))

    def inflow(self, node: str) -> float:
        return sum(w for (s, t), w in self._edges.items() if t == node)

    # ------------------------------------------------------------- algorithms
    def topological_order(self) -> tuple[str, ...]:
        sorter = TopologicalSorter({n: self.predecessors(n) for n in self._nodes})
        try:
            return tuple(sorter.static_order())
        except CycleError as exc:
            raise ValueError(f"Graph contains a cycle: {exc.args[1]}") from exc

    def layers(self) -> dict[str, int]:
        """Longest-path layering from the sources (used for drawing)."""
        layer: dict[str, int] = {}
        for node in self.topological_order():
            preds = self.predecessors(node)
            layer[node] = max((layer[p] + 1 for p in preds), default=0)
        return layer

    def unit_flow(self) -> ProcessGraph:
        """Return a copy weighted by pushing one unit of flow source -> sink."""
        sources = self.sources()
        mass = {n: 0.0 for n in self._nodes}
        for source in sources:
            mass[source] = 1.0 / len(sources)
        result = ProcessGraph(nodes=self._nodes)
        for node in self.topological_order():
            successors = self.successors(node)
            for successor in successors:
                share = mass[node] / len(successors)
                result.add_edge(node, successor, share)
                mass[successor] += share
        return result

    # ------------------------------------------------------ linear combination
    @classmethod
    def linear_combination(cls, terms: Iterable[tuple[float, ProcessGraph]]) -> ProcessGraph:
        result = cls()
        for factor, graph in terms:
            result = result + factor * graph
        return result

    def __mul__(self, factor: float) -> ProcessGraph:
        return ProcessGraph({e: w * factor for e, w in self._edges.items()}, self._nodes)

    __rmul__ = __mul__

    def __add__(self, other: ProcessGraph) -> ProcessGraph:
        result = ProcessGraph(self._edges, self._nodes)
        for node in other.nodes:
            result.add_node(node)
        for (source, target), weight in other.edges.items():
            result.add_edge(source, target, result.weight(source, target) + weight)
        return result

    def max_abs_difference(self, other: ProcessGraph) -> float:
        keys = set(self._edges) | set(other.edges)
        return max((abs(self.weight(*k) - other.weight(*k)) for k in keys), default=0.0)

    # ------------------------------------------------------------------- misc
    def to_dict(self) -> dict:
        return {
            "nodes": list(self._nodes),
            "edges": [
                {"source": s, "target": t, "weight": round(w, 6)}
                for (s, t), w in self._edges.items()
            ],
        }

    def __repr__(self) -> str:
        body = ", ".join(f"{s}->{t}:{w:.3f}" for (s, t), w in self._edges.items())
        return f"ProcessGraph({body})"
