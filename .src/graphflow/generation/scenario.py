"""Ground-truth process model used to synthesise documents.

Nothing in this module is visible to :mod:`graphflow.analysis` - the analysis
has to rediscover structure, mixture weights and timings from the JSON files.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from graphflow.core.graph import OCCURRENCE_SEP, ProcessGraph, occurrence_key


@dataclass(frozen=True)
class GaussianDuration:
    """Expected duration (days) with Gaussian noise, truncated at ``minimum``."""

    mean: float
    std: float
    minimum: float = 0.0

    def sample(self, rng: np.random.Generator) -> float:
        return float(max(self.minimum, rng.normal(self.mean, self.std)))

    def __str__(self) -> str:
        return f"{self.mean:g} ± {self.std:g} d"


@dataclass(frozen=True)
class Activity:
    key: str
    title: str
    trade: str
    contractors: tuple[str, ...]


@dataclass(frozen=True)
class Repetition:
    """Disturbance: an activity has to be repeated (rework) ``k`` extra times.

    ``probabilities[k]`` = P(k extra repetitions), k = 0, 1, 2, ...
    Each repetition is a new document that depends on the previous attempt and
    lasts ``duration`` (rework is usually shorter than the first attempt).
    """

    probabilities: tuple[float, ...]
    duration: GaussianDuration

    def __post_init__(self) -> None:
        if not np.isclose(sum(self.probabilities), 1.0):
            raise ValueError(f"Repetition probabilities must sum to 1, got {sum(self.probabilities)}")

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.choice(len(self.probabilities), p=self.probabilities))

    def __str__(self) -> str:
        shares = " / ".join(f"{p:.0%}" for p in self.probabilities[1:])
        return f"{self.duration}; P(1/2/…×) = {shares}"


@dataclass(frozen=True)
class ProcessVariant:
    """One way of working: an AND-precedence DAG plus activity durations.

    ``predecessors[a]`` lists *all* activities that must be finished before
    ``a`` may start. ``repetitions[a]`` optionally adds rework loops on ``a``.
    """

    name: str
    description: str
    weight: float
    predecessors: Mapping[str, tuple[str, ...]]
    durations: Mapping[str, GaussianDuration]
    repetitions: Mapping[str, Repetition] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = set(self.activities) - set(self.durations)
        if missing:
            raise ValueError(f"Variant {self.name}: no duration model for {sorted(missing)}")
        unknown = set(self.repetitions) - set(self.activities)
        if unknown:
            raise ValueError(f"Variant {self.name}: repetitions for unknown activities {sorted(unknown)}")
        self.graph()  # raises on cycles

    @property
    def activities(self) -> tuple[str, ...]:
        keys = dict.fromkeys(self.predecessors)
        for preds in self.predecessors.values():
            keys.update(dict.fromkeys(preds))
        return tuple(keys)

    def graph(self, repeats: Mapping[str, int] | None = None) -> ProcessGraph:
        """Activity DAG; ``repeats`` unrolls rework loops into a chain
        ``a -> a#2 -> ... -> a#(k+1)`` whose last node feeds a's successors."""
        repeats = repeats or {}
        last = {a: occurrence_key(a, repeats.get(a, 0) + 1) for a in self.activities}
        graph = ProcessGraph(nodes=self.activities)
        for activity in self.activities:
            for k in range(2, repeats.get(activity, 0) + 2):
                graph.add_edge(occurrence_key(activity, k - 1), occurrence_key(activity, k))
        for activity, preds in self.predecessors.items():
            for pred in preds:
                graph.add_edge(last[pred], activity)
        graph.topological_order()
        return graph

    def unit_flow_graph(self, repeats: Mapping[str, int] | None = None) -> ProcessGraph:
        return self.graph(repeats).unit_flow()

    def duration_model(self, node: str) -> GaussianDuration:
        activity, _, occurrence = node.partition(OCCURRENCE_SEP)
        return self.repetitions[activity].duration if occurrence else self.durations[activity]

    def repeat_combinations(self) -> list[tuple[dict[str, int], float]]:
        """All (repeats, probability) combinations of the rework models."""
        keys = list(self.repetitions)
        options = [range(len(self.repetitions[k].probabilities)) for k in keys]
        result = []
        for counts in itertools.product(*options):
            probability = float(np.prod([self.repetitions[k].probabilities[c] for k, c in zip(keys, counts)]))
            result.append(({k: c for k, c in zip(keys, counts) if c}, probability))
        return result

    def nominal_lead_time(self, lag: float, repeats: Mapping[str, int] | None = None) -> float:
        """Critical path length using mean durations (noise ignored)."""
        finish: dict[str, float] = {}
        graph = self.graph(repeats)
        for node in graph.topological_order():
            preds = graph.predecessors(node)
            start = max((finish[p] + lag for p in preds), default=0.0)
            finish[node] = start + self.duration_model(node).mean
        return max(finish.values())


@dataclass(frozen=True)
class ExpandedVariant:
    """A variant with a concrete number of repetitions (ground truth of one topology)."""

    name: str
    weight: float
    graph: ProcessGraph


@dataclass(frozen=True)
class ProcessScenario:
    activities: Mapping[str, Activity]
    variants: tuple[ProcessVariant, ...]
    handoff_lag: GaussianDuration = field(default_factory=lambda: GaussianDuration(1.0, 0.5, 0.0))

    def __post_init__(self) -> None:
        total = sum(v.weight for v in self.variants)
        if not np.isclose(total, 1.0):
            raise ValueError(f"Variant weights must sum to 1, got {total}")
        for variant in self.variants:
            unknown = set(variant.activities) - set(self.activities)
            if unknown:
                raise ValueError(f"Variant {variant.name} uses unknown activities {sorted(unknown)}")

    def sample_variant(self, rng: np.random.Generator) -> ProcessVariant:
        index = rng.choice(len(self.variants), p=[v.weight for v in self.variants])
        return self.variants[index]

    def expanded_variants(self) -> list[ExpandedVariant]:
        """Every distinct topology (variant x repetition counts) with its probability."""
        expanded = []
        for variant in self.variants:
            for repeats, probability in variant.repeat_combinations():
                suffix = "".join(f"+{k}×{a}" for a, k in repeats.items())
                expanded.append(ExpandedVariant(variant.name + suffix, variant.weight * probability,
                                                variant.unit_flow_graph(repeats)))
        return expanded

    def expected_overall_graph(self, include_repetitions: bool = True) -> ProcessGraph:
        if include_repetitions:
            return ProcessGraph.linear_combination((e.weight, e.graph) for e in self.expanded_variants())
        return ProcessGraph.linear_combination((v.weight, v.unit_flow_graph()) for v in self.variants)


def default_scenario(weight_a: float = 0.6, rework: bool = True) -> ProcessScenario:
    """Construction example matching the hand-drawn template.

    * Graph I (A, improved): utilities are pre-integrated into the foundation,
      so the structural frame only waits for one precondition.
    * Graph II (B, legacy): the structural frame waits for foundation works
      *and* a separate, long utility-connection activity (AND join).

    With A = 0.6 the unit-flow overall graph is 0.8 / 0.2 on both stages.

    Disturbance (``rework=True``): in B the utility connection fails its
    acceptance test now and then and must be redone - once (20 %), twice (7 %)
    or three times (3 %). Each rework takes 10 ± 2 days.
    """
    activities = {
        a.key: a
        for a in (
            Activity("site_preparation", "Site preparation", "earthworks",
                     ("TerraMove GmbH", "Groundline AG")),
            Activity("foundation_works", "Foundation works", "concrete",
                     ("Fundamenta Bau", "SolidBase KG", "BetonPro")),
            Activity("utility_connections", "Utility connections", "plumbing & electrical",
                     ("Netzwerk Versorgung", "PipeLine Services")),
            Activity("structural_frame", "Structural frame", "steel & timber",
                     ("FrameWorks AG", "Holzbau Nord", "SteelStruct")),
            Activity("handover", "Inspection & handover", "site management",
                     ("BauAbnahme GmbH",)),
        )
    }
    shared = {
        "site_preparation": GaussianDuration(6.0, 1.0, 1.0),
        "structural_frame": GaussianDuration(18.0, 2.0, 5.0),
        "handover": GaussianDuration(4.0, 0.75, 0.5),
    }
    variant_a = ProcessVariant(
        name="A",
        description="Graph I - improved: integrated foundation & utilities",
        weight=weight_a,
        predecessors={
            "site_preparation": (),
            "foundation_works": ("site_preparation",),
            "structural_frame": ("foundation_works",),
            "handover": ("structural_frame",),
        },
        durations={**shared, "foundation_works": GaussianDuration(16.0, 1.5, 5.0)},
    )
    variant_b = ProcessVariant(
        name="B",
        description="Graph II - legacy: foundation AND separate utility connections",
        weight=1.0 - weight_a,
        predecessors={
            "site_preparation": (),
            "foundation_works": ("site_preparation",),
            "utility_connections": ("site_preparation",),
            "structural_frame": ("foundation_works", "utility_connections"),
            "handover": ("structural_frame",),
        },
        durations={
            **shared,
            "foundation_works": GaussianDuration(14.0, 1.5, 5.0),
            "utility_connections": GaussianDuration(30.0, 2.5, 5.0),
        },
        repetitions={
            "utility_connections": Repetition((0.70, 0.20, 0.07, 0.03), GaussianDuration(10.0, 2.0, 2.0)),
        } if rework else {},
    )
    return ProcessScenario(activities, (variant_a, variant_b), GaussianDuration(1.0, 0.5, 0.0))
