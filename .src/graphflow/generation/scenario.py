"""Ground-truth process model used to synthesise documents.

Nothing in this module is visible to :mod:`graphflow.analysis` - the analysis
has to rediscover structure, mixture weights and timings from the JSON files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from graphflow.core.graph import ProcessGraph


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
class ProcessVariant:
    """One way of working: an AND-precedence DAG plus activity durations.

    ``predecessors[a]`` lists *all* activities that must be finished before
    ``a`` may start.
    """

    name: str
    description: str
    weight: float
    predecessors: Mapping[str, tuple[str, ...]]
    durations: Mapping[str, GaussianDuration]

    def __post_init__(self) -> None:
        missing = set(self.activities) - set(self.durations)
        if missing:
            raise ValueError(f"Variant {self.name}: no duration model for {sorted(missing)}")
        self.graph()  # raises on cycles

    @property
    def activities(self) -> tuple[str, ...]:
        keys = dict.fromkeys(self.predecessors)
        for preds in self.predecessors.values():
            keys.update(dict.fromkeys(preds))
        return tuple(keys)

    def graph(self) -> ProcessGraph:
        graph = ProcessGraph(nodes=self.activities)
        for activity, preds in self.predecessors.items():
            for pred in preds:
                graph.add_edge(pred, activity)
        graph.topological_order()
        return graph

    def unit_flow_graph(self) -> ProcessGraph:
        return self.graph().unit_flow()

    def nominal_lead_time(self, lag: float) -> float:
        """Critical path length using mean durations (noise ignored)."""
        finish: dict[str, float] = {}
        graph = self.graph()
        for activity in graph.topological_order():
            preds = graph.predecessors(activity)
            start = max((finish[p] + lag for p in preds), default=0.0)
            finish[activity] = start + self.durations[activity].mean
        return max(finish.values())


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

    def expected_overall_graph(self) -> ProcessGraph:
        return ProcessGraph.linear_combination((v.weight, v.unit_flow_graph()) for v in self.variants)

    def with_weights(self, weights: Mapping[str, float]) -> ProcessScenario:
        variants = tuple(
            ProcessVariant(v.name, v.description, weights[v.name], v.predecessors, v.durations)
            for v in self.variants
        )
        return ProcessScenario(self.activities, variants, self.handoff_lag)


def default_scenario(weight_a: float = 0.6) -> ProcessScenario:
    """Construction example matching the hand-drawn template.

    * Graph I (A, improved): utilities are pre-integrated into the foundation,
      so the structural frame only waits for one precondition.
    * Graph II (B, legacy): the structural frame waits for foundation works
      *and* a separate, long utility-connection activity (AND join).

    With A = 0.6 the unit-flow overall graph is 0.8 / 0.2 on both stages.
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
    )
    return ProcessScenario(activities, (variant_a, variant_b), GaussianDuration(1.0, 0.5, 0.0))
