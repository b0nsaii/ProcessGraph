"""Figures produced by the analytics layer."""

from __future__ import annotations

import textwrap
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
from graphflow.analytics.rework import NO_REWORK_NAME
from graphflow.core.graph import base_activity, occurrence
from graphflow.core.plotting import PALETTE, DecompositionPlot, save

OVERRIDE_STYLES = (dict(color="#9467bd", lw=1.8, ls=":"), dict(color="#8c564b", lw=1.8, ls="-."))


class AnalyticsVisualizer:
    """Renders the learned graph, the lead-time density and activity durations."""

    def __init__(self, model: ProcessGraphModel, result: AnalyticsResult) -> None:
        self.model = model
        self.result = result
        self.colors = {v.label: PALETTE[i % len(PALETTE)] for i, v in enumerate(model.variants)}

    def plot_all(self, output_dir: Path, show: bool = False) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = [
            self.plot_process_graph(output_dir / "process_graph_model.png", show),
            self.plot_lead_time_density(output_dir / "lead_time_density.png", show),
            self.plot_activity_durations(output_dir / "activity_durations.png", show),
        ]
        if self.result.rework.detected:
            paths.append(self.plot_rework_impact(output_dir / "rework_impact.png", show))
        return paths

    def _title(self, node: str) -> str:
        title = self.model.titles.get(base_activity(node), base_activity(node))
        return title if occurrence(node) == 1 else f"{title} #{occurrence(node)}"

    def _variant_title(self, label: str) -> str:
        extra = self.model.extra_repetitions(label)
        if not extra:
            return f"variant {label}"
        return f"variant {label} = {self.model.family_base(label).label}+{sum(extra.values())}× rework"

    # ---------------------------------------------------------------- graphs
    def plot_process_graph(self, path: Path, show: bool = False) -> Path:
        terms = [(f"{self._variant_title(v.label)} ({len(v.flows)} flows)", v.weight, v.graph)
                 for v in self.model.variants]
        notes = {"overall": self._duration_notes(self.model.flows)}
        for (label, _, _), variant in zip(terms, self.model.variants):
            notes[label] = self._duration_notes(variant.flows)
        plot = DecompositionPlot()
        width, height = plot.figure_size(self.model.overall_graph, terms)
        fig = plt.figure(figsize=(width, height + 0.5))
        fig.suptitle("Process graph learned from documents: overall = Σ weight · variant graph "
                     f"(reconstruction error {self.model.reconstruction_error():.1e})", fontsize=13)
        plot.draw(fig, self.model.overall_graph, f"overall ({len(self.model.flows)} flows)", terms, notes)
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
        overrides = iter(OVERRIDE_STYLES * len(result.curves))
        for curve in result.curves:
            style = styles.get(type(curve.estimator), {})
            if type(curve.estimator) is MonteCarloGraphEstimator and curve.estimator.weight_override:
                style = next(overrides)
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
            ax.plot([], [], color=self.colors[variant.label], lw=8, alpha=0.45,
                    label=self._variant_title(variant.label))
        ax.set_xticks(range(len(activities)))
        ax.set_xticklabels([textwrap.fill(self._title(a), 14) for a in activities], fontsize=9)
        ax.set_ylabel("activity duration (days)")
        ax.set_title("Activity durations observed in the documents, per discovered variant")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        save(fig, path, show)
        return path

    # ---------------------------------------------------------------- rework
    def plot_rework_impact(self, path: Path, show: bool = False) -> Path:
        """Lead time per rework count (left) and actual vs. 'no rework' density (right)."""
        result, rework = self.result, self.result.rework
        fig, (ax_box, ax_pdf) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.25]})

        labels = [v.label for v in self.model.variants if len(self.model.families.get(v.label, ())) < 2
                  and not self.model.extra_repetitions(v.label)]
        for members in rework.families.values():
            labels += [m.label for m in members]
        data = [self.model.variant(label).lead_times for label in labels]
        box = ax_box.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, label in zip(box["boxes"], labels):
            patch.set(facecolor=self.colors[label], alpha=0.5)
        rng = np.random.default_rng(0)
        for i, (label, values) in enumerate(zip(labels, data), start=1):
            ax_box.scatter(i + rng.uniform(-0.18, 0.18, len(values)), values, s=5, color=self.colors[label],
                           alpha=0.35, zorder=3)
        deltas = {m.label: m for members in rework.families.values() for m in members}
        top = max(v.max() for v in data)
        for i, label in enumerate(labels, start=1):
            member = deltas.get(label)
            text = f"n={len(self.model.variant(label).flows)}"
            if member and member.repetitions:
                text = f"Δ {member.delta_median:+.1f} d\n" + text
            ax_box.text(i, top + 2, text, ha="center", va="bottom", fontsize=9)
        ax_box.set_xticks(range(1, len(labels) + 1))
        ax_box.set_xticklabels([self._variant_title(label).replace(" = ", "\n") for label in labels], fontsize=9)
        ax_box.set_ylim(top=top + 10)
        ax_box.set_ylabel("lead time (days)")
        ax_box.set_title("Lead time per discovered variant (Δ = median vs. family base)")
        ax_box.grid(axis="y", alpha=0.3)

        actual = result.curve(MonteCarloGraphEstimator)
        no_rework = result.named_curve(NO_REWORK_NAME)
        ax_pdf.hist(result.observed, bins=70, density=True, color="#dddddd", edgecolor="white",
                    label=f"observed lead times (n={len(result.observed)})")
        ax_pdf.plot(result.grid, actual.pdf, color="#d62728", lw=2, label="Monte Carlo, observed mix (with rework)")
        ax_pdf.plot(result.grid, no_rework.pdf, color="#8c564b", lw=2, ls="-.", label=NO_REWORK_NAME)
        ax_pdf.fill_between(result.grid, no_rework.pdf, actual.pdf, where=actual.pdf > no_rework.pdf,
                            color="#d62728", alpha=0.2, label="probability mass shifted by rework")
        for summary, color in ((rework.actual, "#d62728"), (rework.no_rework, "#8c564b")):
            ax_pdf.axvline(summary.p90, color=color, lw=1, ls=":")
            ax_pdf.text(summary.p90 + 0.5, ax_pdf.get_ylim()[1] * (0.6 if color == "#d62728" else 0.7),
                        f"P90 {summary.p90:.1f} d", color=color, fontsize=9)
        ax_pdf.set_xlabel("time to delivery (days)")
        ax_pdf.set_ylabel("density")
        ax_pdf.set_title(f"Rework impact: mean {rework.actual.mean - rework.no_rework.mean:+.1f} d, "
                         f"P90 {rework.actual.p90 - rework.no_rework.p90:+.1f} d "
                         f"({rework.rework_share:.0%} of flows affected)")
        ax_pdf.legend(fontsize=9, loc="upper right")

        inset = ax_pdf.inset_axes([0.55, 0.12, 0.42, 0.32])
        inset.semilogy(result.grid, actual.pdf, color="#d62728", lw=1.4)
        inset.semilogy(result.grid, no_rework.pdf, color="#8c564b", lw=1.4, ls="-.")
        inset.set_ylim(1e-4, max(actual.pdf.max(), no_rework.pdf.max()) * 2)
        inset.set_title("log scale: rework tail", fontsize=8)
        inset.tick_params(labelsize=7)
        save(fig, path, show)
        return path
