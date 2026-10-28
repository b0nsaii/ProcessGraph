"""Analytics facade: runs estimators, computes statistics, triggers plots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from graphflow.analysis.model import ProcessGraphModel
from graphflow.analytics.estimators import (
    EmpiricalKDEEstimator,
    LeadTimeDensityEstimator,
    MonteCarloGraphEstimator,
    VariantMixtureEstimator,
)


@dataclass(frozen=True)
class LeadTimeStatistics:
    label: str
    count: int
    mean: float
    std: float
    p10: float
    p50: float
    p90: float

    @classmethod
    def from_samples(cls, label: str, samples: np.ndarray) -> LeadTimeStatistics:
        p10, p50, p90 = np.percentile(samples, [10, 50, 90])
        return cls(label, len(samples), float(np.mean(samples)), float(np.std(samples)),
                   float(p10), float(p50), float(p90))


@dataclass
class DensityCurve:
    estimator: LeadTimeDensityEstimator
    pdf: np.ndarray
    components: dict[str, np.ndarray]
    modes: list[float]


@dataclass
class AnalyticsResult:
    grid: np.ndarray
    observed: np.ndarray
    curves: list[DensityCurve] = field(default_factory=list)
    statistics: list[LeadTimeStatistics] = field(default_factory=list)

    def curve(self, estimator_type: type) -> DensityCurve:
        return next(c for c in self.curves if type(c.estimator) is estimator_type)

    def report(self) -> str:
        lines = ["Lead time (days)           n     mean    std    P10    P50    P90"]
        lines += [f"  {s.label:<20} {s.count:>6} {s.mean:>7.1f} {s.std:>6.1f} "
                  f"{s.p10:>6.1f} {s.p50:>6.1f} {s.p90:>6.1f}" for s in self.statistics]
        lines.append("Density modes:")
        for curve in self.curves:
            modes = ", ".join(f"{m:.1f} d" for m in curve.modes)
            lines.append(f"  {curve.estimator.name:<34} {modes}")
        return "\n".join(lines)


class LeadTimeAnalytics:
    """Estimates the time-to-delivery density from a fitted :class:`ProcessGraphModel`."""

    def __init__(
        self,
        model: ProcessGraphModel,
        estimators: Sequence[LeadTimeDensityEstimator] | None = None,
        grid_points: int = 600,
    ) -> None:
        self.model = model
        self.estimators = list(estimators) if estimators is not None else self.default_estimators()
        self.grid_points = grid_points
        self.result: AnalyticsResult | None = None

    @staticmethod
    def default_estimators() -> list[LeadTimeDensityEstimator]:
        return [EmpiricalKDEEstimator(), VariantMixtureEstimator(), MonteCarloGraphEstimator()]

    def run(self) -> AnalyticsResult:
        observed = self.model.lead_times
        span = np.ptp(observed) or 1.0
        grid = np.linspace(observed.min() - 0.15 * span, observed.max() + 0.15 * span, self.grid_points)
        result = AnalyticsResult(grid=grid, observed=observed)
        for estimator in self.estimators:
            estimator.fit(self.model)
            result.curves.append(DensityCurve(estimator, estimator.pdf(grid),
                                              estimator.components(grid), estimator.modes(grid)))
        result.statistics.append(LeadTimeStatistics.from_samples("all flows", observed))
        for variant in self.model.variants:
            result.statistics.append(LeadTimeStatistics.from_samples(f"variant {variant.label}",
                                                                     variant.lead_times))
        self.result = result
        return result

    def visualize(self, output_dir: Path, show: bool = False) -> list[Path]:
        """Run (if needed) and render all analytics figures."""
        from graphflow.analytics.visualization import AnalyticsVisualizer

        result = self.result or self.run()
        return AnalyticsVisualizer(self.model, result).plot_all(Path(output_dir), show=show)
