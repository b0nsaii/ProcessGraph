"""Lead-time (time-to-delivery) density estimators.

All estimators share the :class:`LeadTimeDensityEstimator` interface so the
analytics layer can run, compare and plot them uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, norm

from graphflow.analysis.model import DiscoveredVariant, ProcessGraphModel


def _kde_pdf(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """KDE that degrades gracefully for tiny / degenerate samples."""
    if len(samples) >= 3 and np.ptp(samples) > 0:
        return gaussian_kde(samples)(grid)
    return norm.pdf(grid, loc=float(np.mean(samples)), scale=0.5)


class LeadTimeDensityEstimator(ABC):
    """Base class: fit on a :class:`ProcessGraphModel`, evaluate a pdf on a grid."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._fitted = False

    def fit(self, model: ProcessGraphModel) -> LeadTimeDensityEstimator:
        self._fit(model)
        self._fitted = True
        return self

    @abstractmethod
    def _fit(self, model: ProcessGraphModel) -> None: ...

    @abstractmethod
    def _pdf(self, grid: np.ndarray) -> np.ndarray: ...

    def pdf(self, grid: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} must be fitted before evaluation")
        return self._pdf(np.asarray(grid, dtype=float))

    def components(self, grid: np.ndarray) -> dict[str, np.ndarray]:
        """Weighted per-variant contributions (empty if not applicable)."""
        return {}

    def cdf(self, grid: np.ndarray) -> np.ndarray:
        density = self.pdf(grid)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(grid))])
        return cdf / cdf[-1]

    def mean(self, grid: np.ndarray) -> float:
        density = self.pdf(grid)
        return float(np.trapezoid(grid * density, grid) / np.trapezoid(density, grid))

    def quantile(self, grid: np.ndarray, q: float) -> float:
        return float(np.interp(q, self.cdf(grid), grid))

    def modes(self, grid: np.ndarray, min_relative_height: float = 0.05) -> list[float]:
        density = self.pdf(grid)
        peaks, _ = find_peaks(density, height=min_relative_height * density.max(),
                              prominence=min_relative_height * density.max())
        return [float(grid[i]) for i in peaks]


class EmpiricalKDEEstimator(LeadTimeDensityEstimator):
    """Gaussian KDE over all observed lead times - ignores the graph entirely."""

    def __init__(self, name: str = "Empirical KDE (all flows)") -> None:
        super().__init__(name)
        self._samples = np.empty(0)

    def _fit(self, model: ProcessGraphModel) -> None:
        self._samples = model.lead_times

    def _pdf(self, grid: np.ndarray) -> np.ndarray:
        return _kde_pdf(self._samples, grid)


class _WeightedVariantEstimator(LeadTimeDensityEstimator):
    """Shared logic for mixtures ``Σ w_k · p_k(t)`` over discovered variants."""

    def __init__(self, name: str, weights: Mapping[str, float] | None = None) -> None:
        super().__init__(name)
        self.weight_override = dict(weights) if weights else None
        self._samples: dict[str, np.ndarray] = {}
        self._weights: dict[str, float] = {}

    def _fit(self, model: ProcessGraphModel) -> None:
        raw = self.weight_override or {v.label: v.weight for v in model.variants}
        unknown = set(raw) - {v.label for v in model.variants}
        if unknown:
            raise ValueError(f"Unknown variant label(s) {sorted(unknown)}")
        total = sum(raw.values())
        self._weights = {v.label: raw.get(v.label, 0.0) / total for v in model.variants}
        self._samples = {v.label: self._variant_samples(v) for v in model.variants
                         if self._weights[v.label] > 0}

    @abstractmethod
    def _variant_samples(self, variant: DiscoveredVariant) -> np.ndarray: ...

    def components(self, grid: np.ndarray) -> dict[str, np.ndarray]:
        return {label: self._weights[label] * _kde_pdf(samples, grid)
                for label, samples in self._samples.items()}

    def _pdf(self, grid: np.ndarray) -> np.ndarray:
        return np.sum(list(self.components(grid).values()), axis=0)


class VariantMixtureEstimator(_WeightedVariantEstimator):
    """Mixture of per-variant KDEs of the *observed* lead times."""

    def __init__(self, name: str = "Variant mixture Σ w·KDE") -> None:
        super().__init__(name)

    def _variant_samples(self, variant: DiscoveredVariant) -> np.ndarray:
        return variant.lead_times


class MonteCarloGraphEstimator(_WeightedVariantEstimator):
    """Simulates schedules on each learned variant graph.

    Activity durations and start delays (after the last predecessor finished)
    are bootstrapped from the observed documents (non-parametric); an activity
    starts once all predecessors are done (AND join). Optional ``weights``
    enable what-if scenarios (e.g. ``{"A": 1}``).
    """

    def __init__(self, n_samples: int = 20_000, seed: int = 0,
                 weights: Mapping[str, float] | None = None, name: str | None = None) -> None:
        default = "Monte Carlo graph simulation"
        if weights:
            default = "What-if " + ", ".join(f"{k}={v:.2f}".rstrip("0").rstrip(".") for k, v in weights.items())
        super().__init__(name or default, weights)
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)

    def _variant_samples(self, variant: DiscoveredVariant) -> np.ndarray:
        graph = variant.graph
        durations, delays = variant.durations(), variant.start_delays()
        n = self.n_samples
        finish: dict[str, np.ndarray] = {}
        for activity in graph.topological_order():
            preds = graph.predecessors(activity)
            if preds:
                ready = np.max([finish[p] for p in preds], axis=0)
                start = ready + self.rng.choice(delays[activity], n)
            else:
                start = np.zeros(n)
            finish[activity] = start + self.rng.choice(durations[activity], n)
        return np.max(list(finish.values()), axis=0)
