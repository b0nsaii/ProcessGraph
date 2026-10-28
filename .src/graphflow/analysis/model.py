"""Data-driven process graph model: overall graph + variant decomposition."""

from __future__ import annotations

import string
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from graphflow.analysis.documents import DocumentRepository
from graphflow.analysis.flows import Flow, FlowExtractor
from graphflow.core.graph import Edge, ProcessGraph, base_activity


@dataclass(frozen=True)
class DiscoveredVariant:
    """A sub-graph (way of working) found in the data together with its share."""

    label: str
    flows: tuple[Flow, ...]
    weight: float
    graph: ProcessGraph

    @property
    def lead_times(self) -> np.ndarray:
        return np.array([f.lead_time_days for f in self.flows])

    @property
    def repetitions(self) -> dict[str, int]:
        """Extra occurrences per activity (identical for all flows of a variant)."""
        return self.flows[0].repetitions

    @property
    def total_repetitions(self) -> int:
        return sum(self.repetitions.values())

    @property
    def collapsed_signature(self) -> tuple[frozenset[Edge], frozenset[str]]:
        """Topology with repetitions folded back onto their base activity."""
        edges = frozenset((base_activity(s), base_activity(t)) for s, t in self.graph.structure
                          if base_activity(s) != base_activity(t))
        return edges, frozenset(base_activity(n) for n in self.graph.nodes)

    def durations(self) -> dict[str, np.ndarray]:
        samples: dict[str, list[float]] = {}
        for flow in self.flows:
            for activity, duration in flow.activity_durations():
                samples.setdefault(activity, []).append(duration)
        return {k: np.array(v) for k, v in samples.items()}

    def start_delays(self) -> dict[str, np.ndarray]:
        samples: dict[str, list[float]] = {}
        for flow in self.flows:
            for activity, delay in flow.start_delays():
                samples.setdefault(activity, []).append(delay)
        return {k: np.array(v) for k, v in samples.items()}


class ProcessGraphModel:
    """Learns the overall weighted graph and its linear decomposition from flows.

    * ``overall_graph``: mean of the per-flow unit-flow graphs.
    * ``variants``: flows grouped by identical topology; weight = share of flows.
      Labels are assigned A, B, C, ... by descending weight.
    * By construction ``overall == sum(weight_k * variant_k.graph)``.
    * ``families``: variants that only differ by repeated activities (rework,
      detected as several documents of the same activity within one flow) are
      grouped; the member with the fewest repetitions is the family base.
    """

    def __init__(self, min_variant_share: float = 0.0) -> None:
        self.min_variant_share = min_variant_share
        self.flows: tuple[Flow, ...] = ()
        self.variants: tuple[DiscoveredVariant, ...] = ()
        self.overall_graph = ProcessGraph()
        self.families: dict[str, tuple[DiscoveredVariant, ...]] = {}
        self.titles: dict[str, str] = {}
        self.issues: list[str] = []

    @classmethod
    def from_directory(cls, directory: Path, **kwargs) -> ProcessGraphModel:
        repository = DocumentRepository(directory)
        documents = repository.load()
        extractor = FlowExtractor()
        model = cls(**kwargs).fit(extractor.extract(documents))
        model.issues = repository.issues + [f"dangling link {a} -> {b}" for a, b in extractor.dangling_links]
        return model

    def fit(self, flows: Sequence[Flow]) -> ProcessGraphModel:
        if not flows:
            raise ValueError("Cannot fit a model without flows")
        self.flows = tuple(flows)
        self.titles = {d.activity: d.title for f in self.flows for d in f.documents}

        groups: dict[object, list[Flow]] = {}
        for flow in self.flows:
            groups.setdefault(flow.signature, []).append(flow)
        groups = {k: v for k, v in groups.items() if len(v) / len(self.flows) >= self.min_variant_share}
        kept = sum(len(v) for v in groups.values())

        ordered = sorted(groups.values(), key=len, reverse=True)
        labels = list(string.ascii_uppercase) + [f"V{i}" for i in range(27, 27 + len(ordered))]
        self.variants = tuple(
            DiscoveredVariant(labels[i], tuple(fl), len(fl) / kept, fl[0].unit_flow_graph)
            for i, fl in enumerate(ordered)
        )
        kept_flows = [f for v in self.variants for f in v.flows]
        self.overall_graph = ProcessGraph.linear_combination(
            (1.0 / len(kept_flows), f.unit_flow_graph) for f in kept_flows
        )
        self._build_families()
        return self

    def _build_families(self) -> None:
        grouped: dict[object, list[DiscoveredVariant]] = {}
        for variant in self.variants:
            grouped.setdefault(variant.collapsed_signature, []).append(variant)
        self.families = {}
        for members in grouped.values():
            members.sort(key=lambda v: (v.total_repetitions, -v.weight))
            self.families[members[0].label] = tuple(members)

    # ------------------------------------------------------------- families
    @property
    def has_rework(self) -> bool:
        return any(v.repetitions for v in self.variants)

    def family_base(self, label: str) -> DiscoveredVariant:
        for base, members in self.families.items():
            if any(m.label == label for m in members):
                return self.variant(base)
        raise KeyError(label)

    def extra_repetitions(self, label: str) -> dict[str, int]:
        """Repetitions of ``label`` on top of its family base."""
        variant, base = self.variant(label), self.family_base(label)
        extra = {a: k - base.repetitions.get(a, 0) for a, k in variant.repetitions.items()}
        return {a: k for a, k in extra.items() if k > 0}

    def describe(self, label: str) -> str:
        base = self.family_base(label)
        extra = self.extra_repetitions(label)
        if not extra:
            return f"{label} (base path)"
        return f"{base.label} + " + ", ".join(f"{k}× {a} rework" for a, k in extra.items())

    def no_rework_weights(self) -> dict[str, float]:
        """What-if weights: every family's mass moved onto its base variant."""
        return {base: sum(m.weight for m in members) for base, members in self.families.items()}

    # ------------------------------------------------------------- inspection
    def variant(self, label: str) -> DiscoveredVariant:
        for variant in self.variants:
            if variant.label == label:
                return variant
        raise KeyError(label)

    def reconstruction(self) -> ProcessGraph:
        return ProcessGraph.linear_combination((v.weight, v.graph) for v in self.variants)

    def reconstruction_error(self) -> float:
        return self.overall_graph.max_abs_difference(self.reconstruction())

    def occurrence_probability(self) -> ProcessGraph:
        """P(edge appears in a flow) - complementary, non-normalised view."""
        return ProcessGraph.linear_combination(
            (v.weight, ProcessGraph(dict.fromkeys(v.graph.structure, 1.0), v.graph.nodes))
            for v in self.variants
        )

    @property
    def lead_times(self) -> np.ndarray:
        return np.concatenate([v.lead_times for v in self.variants])

    def summary(self) -> str:
        lines = [
            f"Flows: {len(self.flows)}  documents: {sum(len(f) for f in self.flows)}  "
            f"variants: {len(self.variants)}",
            "Overall graph (unit-flow edge weights):",
        ]
        lines += [f"  {s:>20} -> {t:<20} {w:.3f}" for (s, t), w in self.overall_graph.edges.items()]
        lines.append("Decomposition: overall = " + " + ".join(f"{v.weight:.3f}·{v.label}" for v in self.variants))
        for v in self.variants:
            lines.append(f"  Variant {v.label}: {len(v.flows)} flows, weight {v.weight:.3f}  [{self.describe(v.label)}]")
            lines += [f"    {s:>20} -> {t:<20} {w:.3f}" for (s, t), w in v.graph.edges.items()]
        lines.append("Families (variants identical up to repeated activities):")
        for base, members in self.families.items():
            lines.append(f"  {base}: " + ", ".join(f"{m.label} ({m.weight:.3f})" for m in members)
                         + f"  total {sum(m.weight for m in members):.3f}")
        lines.append(f"Reconstruction error |overall - Σ w·G|: {self.reconstruction_error():.2e}")
        if self.issues:
            lines.append(f"Data issues: {len(self.issues)} (first: {self.issues[0]})")
        return "\n".join(lines)
