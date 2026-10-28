"""Figures produced by the analytics layer."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from graphflow.analysis.model import ProcessGraphModel
from graphflow.analytics.estimators import (
    EmpiricalKDEEstimator,
    MonteCarloGraphEstimator,
    VariantMixtureEstimator,
)
from graphflow.analytics.report import AnalyticsResult
from graphflow.core.plotting import PALETTE, DecompositionPlot, save


class AnalyticsVisualizer:
    """Renders the learned graph, the lead-time density and activity durations."""

    def __init__(self, model: ProcessGraphModel, result: AnalyticsResult) -> None:
        self.model = model
        self.result = result
        self.colors = {v.label: PALETTE[i % len(PALETTE)] for i, v in enumerate(model.variants)}

    def plot_all(self, output_dir: Path, show: bool = False) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        return [
            self.plot_process_graph(output_dir / "process_graph_model.png", show),
            self.plot_lead_time_density(output_dir / "lead_time_density.png", show),
            self.plot_activity_durations(output_dir / "activity_durations.png", show),
        ]

    # ---------------------------------------------------------------- graphs
    def plot_process_graph(self, path: Path, show: bool = False) -> Path:
        fig = plt.figure(figsize=(18, 3.3))
        fig.suptitle("Process graph learned from documents: overall = Σ weight · variant graph "
                     f"(reconstruction error {self.model.reconstruction_error():.1e})", fontsize=13)
        terms = [(f"variant {v.label} ({len(v.flows)} flows)", v.weight, v.graph) for v in self.model.variants]
        notes = {"overall": self._duration_notes(self.model.flows)}
        for (label, _, _), variant in zip(terms, self.model.variants):
            notes[label] = self._duration_notes(variant.flows)
        DecompositionPlot().draw(fig, self.model.overall_graph,
                                 f"overall ({len(self.model.flows)} flows)", terms, notes)
        save(fig, path, show)
        return path

    @staticmethod
    def _duration_notes(flows) -> dict[str, str]:
        samples: dict[str, list[float]] = {}
        for flow in flows:
            for activity, duration in flow.activity_durations():
                samples.setdefault(activity, []).append(duration)
        return {k: f"{np.mean(v):.1f} ± {np.std(v):.1f} d" for k, v in samples.items()}

    # --------------------------------------------------------------- density
    def plot_lead_time_density(self, path: Path, show: bool = False) -> Path:
        result = self.result
        fig, (ax, ax_tab) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [2.6, 1]})
        ax.hist(result.observed, bins=60, density=True, color="#cccccc", edgecolor="white",
                label=f"observed lead times (n={len(result.observed)})")

        mixture = result.curve(VariantMixtureEstimator)
        for label, component in mixture.components.items():
            weight = self.model.variant(label).weight
            ax.fill_between(result.grid, component, color=self.colors[label], alpha=0.25,
                            label=f"variant {label} component (w={weight:.2f})")

        styles = {EmpiricalKDEEstimator: dict(color="black", lw=2.2),
                  VariantMixtureEstimator: dict(color="#1f77b4", lw=1.4, ls="-."),
                  MonteCarloGraphEstimator: dict(color="#d62728", lw=1.8, ls="--")}
        for curve in result.curves:
            style = styles.get(type(curve.estimator), {})
            if type(curve.estimator) is MonteCarloGraphEstimator and curve.estimator.weight_override:
                style = dict(color="#9467bd", lw=1.8, ls=":")
            ax.plot(result.grid, curve.pdf, label=curve.estimator.name, **style)

        empirical = result.curve(EmpiricalKDEEstimator)
        top = max(max(c.pdf.max() for c in result.curves), max(p.get_height() for p in ax.patches)) * 1.12
        for mode in empirical.modes:
            ax.axvline(mode, color="black", lw=0.8, ls=":")
            ax.annotate(f"mode ≈ {mode:.1f} d", (mode, top * 0.97), ha="center", va="top", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#999999"))
        ax.set_ylim(0, top)
        ax.set_xlabel("time to delivery (days from first activity start to last activity end)")
        ax.set_ylabel("density")
        ax.set_title("Estimated time-to-delivery density")
        ax.legend(fontsize=8.5, loc="upper right")

        ax_tab.axis("off")
        rows = [[s.label, s.count, f"{s.mean:.1f}", f"{s.std:.1f}", f"{s.p10:.1f}", f"{s.p50:.1f}",
                 f"{s.p90:.1f}"] for s in result.statistics]
        table = ax_tab.table(cellText=rows, colLabels=["", "n", "mean", "σ", "P10", "P50", "P90"],
                             loc="center", cellLoc="center",
                             colWidths=[0.28, 0.12, 0.12, 0.1, 0.12, 0.12, 0.12])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.6)
        ax_tab.set_title("Lead time statistics (days)")
        save(fig, path, show)
        return path

    # ------------------------------------------------------------- durations
    def plot_activity_durations(self, path: Path, show: bool = False) -> Path:
        activities = list(self.model.overall_graph.topological_order())
        variants = self.model.variants
        fig, ax = plt.subplots(figsize=(14, 5.5))
        width = 0.8 / max(len(variants), 1)
        for i, variant in enumerate(variants):
            durations = variant.durations()
            present = [j for j, a in enumerate(activities) if a in durations]
            positions = [j + (i - (len(variants) - 1) / 2) * width for j in present]
            box = ax.boxplot([durations[activities[j]] for j in present], positions=positions,
                             widths=width * 0.85, patch_artist=True, showfliers=False)
            for patch in box["boxes"]:
                patch.set(facecolor=self.colors[variant.label], alpha=0.45)
            ax.plot([], [], color=self.colors[variant.label], lw=8, alpha=0.45, label=f"variant {variant.label}")
        ax.set_xticks(range(len(activities)))
        ax.set_xticklabels([self.model.titles.get(a, a) for a in activities])
        ax.set_ylabel("activity duration (days)")
        ax.set_title("Activity durations observed in the documents, per discovered variant")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        save(fig, path, show)
        return path
