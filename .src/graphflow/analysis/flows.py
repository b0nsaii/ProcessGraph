"""Reconstruction of flows (projects) from interlinked documents."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property

from graphflow.analysis.documents import SECONDS_PER_DAY, ActivityDocument
from graphflow.core.graph import Edge, ProcessGraph


class Flow:
    """A connected set of documents, i.e. one path from start to end."""

    def __init__(self, documents: Iterable[ActivityDocument]) -> None:
        self.documents = tuple(sorted(documents, key=lambda d: (d.start, d.document_id)))
        self.by_id = {d.document_id: d for d in self.documents}

    @cached_property
    def activity_graph(self) -> ProcessGraph:
        graph = ProcessGraph(nodes=(d.activity for d in self.documents))
        for document in self.documents:
            for parent_id in document.depends_on:
                if parent_id in self.by_id:
                    graph.add_edge(self.by_id[parent_id].activity, document.activity)
        return graph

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
        return [(d.activity, d.duration_days) for d in self.documents]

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
                delays.append((document.activity, (document.start - ready).total_seconds() / SECONDS_PER_DAY))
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
