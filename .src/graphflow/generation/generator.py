"""Synthesises interlinked JSON activity documents from a :class:`ProcessScenario`."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from graphflow.core.graph import OCCURRENCE_SEP
from graphflow.generation.scenario import ProcessScenario, ProcessVariant

TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"


@dataclass
class GenerationResult:
    documents: list[dict] = field(default_factory=list)
    project_variants: dict[str, str] = field(default_factory=dict)

    @property
    def variant_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for name in self.project_variants.values():
            counts[name] = counts.get(name, 0) + 1
        return counts


class DocumentGenerator:
    """Simulates projects (flows) and emits one JSON document per activity.

    Scheduling rule: an activity starts after *all* its predecessors have
    finished plus a random hand-off lag; its end time is start + a Gaussian
    duration sample of the variant's duration model.
    """

    def __init__(
        self,
        scenario: ProcessScenario,
        seed: int = 42,
        period_start: datetime = datetime(2023, 1, 2, 7, 0),
        period_days: int = 3 * 365,
    ) -> None:
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)
        self.period_start = period_start
        self.period_days = period_days

    def generate(self, target_documents: int) -> GenerationResult:
        """Generate whole projects until at least ``target_documents`` exist."""
        result = GenerationResult()
        index = 0
        while len(result.documents) < target_documents:
            project_id = f"PRJ-{index + 1:05d}"
            variant = self.scenario.sample_variant(self.rng)
            repeats = self.sample_repeats(variant)
            result.documents.extend(self.generate_project(project_id, variant, repeats))
            result.project_variants[project_id] = variant.name + "".join(
                f"+{k}×{a}" for a, k in repeats.items())
            index += 1
        return result

    def sample_repeats(self, variant: ProcessVariant) -> dict[str, int]:
        counts = {a: r.sample(self.rng) for a, r in variant.repetitions.items()}
        return {a: k for a, k in counts.items() if k}

    def generate_project(self, project_id: str, variant: ProcessVariant,
                         repeats: dict[str, int] | None = None) -> list[dict]:
        graph = variant.graph(repeats)
        project_start = self.period_start + timedelta(days=float(self.rng.uniform(0, self.period_days)))
        ends: dict[str, datetime] = {}
        ids: dict[str, str] = {}
        documents = []
        for node in graph.topological_order():
            key, _, occurrence = node.partition(OCCURRENCE_SEP)
            preds = graph.predecessors(node)
            start = max(
                (ends[p] + self._days(self.scenario.handoff_lag.sample(self.rng)) for p in preds),
                default=project_start,
            )
            end = start + self._days(variant.duration_model(node).sample(self.rng))
            ends[node] = end
            ids[node] = self._document_id()
            activity = self.scenario.activities[key]
            document = {
                "document_id": ids[node],
                "document_type": "activity_record",
                "project_id": project_id,
                "activity": key,
                "title": activity.title,
                "trade": activity.trade,
                "contractor": str(self.rng.choice(activity.contractors)),
                "depends_on": [ids[p] for p in preds],
                "start_time": start.strftime(TIMESTAMP_FORMAT),
                "end_time": end.strftime(TIMESTAMP_FORMAT),
                "status": "completed",
            }
            if occurrence:
                document["remarks"] = "Rework after failed acceptance test"
            documents.append(document)
        return documents

    def _document_id(self) -> str:
        return f"DOC-{uuid.UUID(bytes=self.rng.bytes(16), version=4)}"

    @staticmethod
    def _days(value: float) -> timedelta:
        return timedelta(minutes=round(value * 24 * 60))


class DocumentWriter:
    """Writes documents as ``<document_id>.json`` and a ground-truth manifest.

    The manifest lives *next to* the document folder so the analysis (which
    only reads ``<directory>/*.json``) never sees it.
    """

    MANIFEST_NAME = "generation_manifest.json"

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    @property
    def manifest_path(self) -> Path:
        return self.directory.parent / self.MANIFEST_NAME

    def write(self, result: GenerationResult, scenario: ProcessScenario, seed: int) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        for old in self.directory.glob("*.json"):
            old.unlink()
        for document in result.documents:
            path = self.directory / f"{document['document_id']}.json"
            path.write_text(json.dumps(document, indent=2), encoding="utf-8")
        manifest = {
            "seed": seed,
            "documents": len(result.documents),
            "projects": len(result.project_variants),
            "variant_counts": result.variant_counts,
            "variants": {
                v.name: {
                    "description": v.description,
                    "weight": v.weight,
                    "predecessors": {k: list(p) for k, p in v.predecessors.items()},
                    "durations_days": {k: [d.mean, d.std, d.minimum] for k, d in v.durations.items()},
                    "repetitions": {k: {"probabilities": list(r.probabilities),
                                        "duration_days": [r.duration.mean, r.duration.std, r.duration.minimum]}
                                    for k, r in v.repetitions.items()},
                }
                for v in scenario.variants
            },
            "handoff_lag_days": [scenario.handoff_lag.mean, scenario.handoff_lag.std],
            "expected_variant_weights": {e.name: round(e.weight, 6) for e in scenario.expanded_variants()},
            "expected_overall_graph": scenario.expected_overall_graph().to_dict(),
            "project_variants": result.project_variants,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
