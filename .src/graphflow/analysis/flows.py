"""Reconstruction of flows (projects) from interlinked documents."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property

from graphflow.analysis.documents import SECONDS_PER_DAY, ActivityDocument
from graphflow.core.graph import Edge, ProcessGraph, occurrence_key


class Flow:
    """A connected set of documents, i.e. one path from start to end."""

    def __init__(self, documents: Iterable[ActivityDocument]) -> None:
        self.documents = tuple(sorted(documents, key=lambda d: (d.start, d.document_id)))
        self.by_id = {d.document_id: d for d in self.documents}
        self.node_keys = self._assign_node_keys()

    def _assign_node_keys(self) -> dict[str, str]:
        """Map document id -> node key. An activity that occurs several times in
        one flow (e.g. rework) gets keys ``a``, ``a#2``, ... in start order, so
        repetitions become distinct nodes and the graph stays acyclic."""
        seen: dict[str, int] = {}
        keys = {}
        for document in self.documents:  # sorted by (start, id)
            seen[document.activity] = seen.get(document.activity, 0) + 1
            keys[document.document_id] = occurrence_key(document.activity, seen[document.activity])
        return keys

    def node(self, document: ActivityDocument) -> str:
        return self.node_keys[document.document_id]

    @cached_property
    def activity_graph(self) -> ProcessGraph:
        graph = ProcessGraph(nodes=(self.node(d) for d in self.documents))
        for document in self.documents:
            for parent_id in document.depends_on:
                if parent_id in self.by_id:
                    graph.add_edge(self.node(self.by_id[parent_id]), self.node(document))
        return graph

    @property
    def repetitions(self) -> dict[str, int]:
        """Number of extra occurrences per activity (0 entries omitted)."""
        counts: dict[str, int] = {}
        for document in self.documents:
            counts[document.activity] = counts.get(document.activity, 0) + 1
        return {a: n - 1 for a, n in counts.items() if n > 1}

    @property
    def signature(self) -> tuple[frozenset[Edge], frozenset[str]]:
        """Topology fingerprint: activity edges plus the activity set."""
        return self.activity_graph.structure, frozenset(self.activity_graph.nodes)

    @cached_property
    def unit_flow_graph(self) -> ProcessGraph:
        return self.activity_graph.unit_flow()

    @property
    def start(self):
        return min(d.start for d in self.documents)

    @property
    def end(self):
        return max(d.end for d in self.documents)

    @property
    def lead_time_days(self) -> float:
        return (self.end - self.start).total_seconds() / SECONDS_PER_DAY

    def activity_durations(self) -> list[tuple[str, float]]:
        return [(self.node(d), d.duration_days) for d in self.documents]

    def start_delays(self) -> list[tuple[str, float]]:
        """Delay between the *last* predecessor finishing and the activity starting.

        Measuring against the latest predecessor (not each one) keeps waiting
        time at AND joins out of the hand-off delay.
        """
        delays = []
        for document in self.documents:
            parents = [self.by_id[p] for p in document.depends_on if p in self.by_id]
            if parents:
                ready = max(p.end for p in parents)
                delays.append((self.node(document), (document.start - ready).total_seconds() / SECONDS_PER_DAY))
        return delays

    def __len__(self) -> int:
        return len(self.documents)


class FlowExtractor:
    """Groups documents into flows = weakly connected components of the link graph.

    Grouping relies purely on ``depends_on`` links (not on ``project_id``).
    """

    def __init__(self) -> None:
        self.dangling_links: list[tuple[str, str]] = []

    def extract(self, documents: Iterable[ActivityDocument]) -> list[Flow]:
        documents = list(documents)
        parent = {d.document_id: d.document_id for d in documents}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        self.dangling_links.clear()
        for document in documents:
            for dep in document.depends_on:
                if dep not in parent:
                    self.dangling_links.append((document.document_id, dep))
                    continue
                root_a, root_b = find(document.document_id), find(dep)
                if root_a != root_b:
                    parent[root_a] = root_b

        groups: dict[str, list[ActivityDocument]] = {}
        for document in documents:
            groups.setdefault(find(document.document_id), []).append(document)
        return sorted((Flow(g) for g in groups.values()), key=lambda f: f.start)
