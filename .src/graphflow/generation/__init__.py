"""Synthetic data generation (ground truth). Not used by the analysis package."""

from graphflow.generation.generator import DocumentGenerator, DocumentWriter, GenerationResult
from graphflow.generation.scenario import (
    Activity,
    GaussianDuration,
    ProcessScenario,
    ProcessVariant,
    Repetition,
    default_scenario,
)

__all__ = [
    "Activity",
    "DocumentGenerator",
    "DocumentWriter",
    "GaussianDuration",
    "GenerationResult",
    "ProcessScenario",
    "ProcessVariant",
    "Repetition",
    "default_scenario",
]
