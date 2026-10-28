"""Clean, annotated rendition of the hand-drawn template sketch."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from graphflow.core.plotting import PALETTE, DagPlotter, DecompositionPlot, save
from graphflow.generation.generator import DocumentGenerator
from graphflow.generation.scenario import ProcessScenario


class TemplateFigure:
    """Renders ``overall = A · graph I + B · graph II`` plus model facts."""

    def __init__(self, scenario: ProcessScenario, target_documents: int = 5000) -> None:
        self.scenario = scenario
        self.target_documents = target_documents

    def render(self, path: Path, show: bool = False) -> Path:
        fig = plt.figure(figsize=(19, 8.0))
        top, bottom = fig.subfigures(2, 1, height_ratios=[0.42, 0.58], hspace=0.0)
        fig.suptitle("Template: construction workflow as a mixture of process graphs",
                     fontsize=16, fontweight="bold")

        variants = self.scenario.variants
        roman = ("I", "II", "III", "IV")
        terms = [(f"{v.name} · graph {roman[i]}", v.weight, v.unit_flow_graph())
                 for i, v in enumerate(variants)]
        notes = {label: {k: str(d) for k, d in v.durations.items()}
                 for (label, _, _), v in zip(terms, variants)}
        overall = self.scenario.expected_overall_graph(include_repetitions=False)
        axes = DecompositionPlot().draw(top, overall, "overall (pool of all flows, rework folded)",
                                        terms, notes)
        for i, variant in enumerate(variants):
            for activity, repetition in variant.repetitions.items():
                text = f"rework ↺ {1 - repetition.probabilities[0]:.0%}"
                DagPlotter(color=PALETTE[i]).annotate_loop(axes[i + 1], terms[i][2], activity, text)
                share = variant.weight * (1 - repetition.probabilities[0])
                DagPlotter().annotate_loop(axes[0], overall, activity, f"rework ↺ {share:.0%}")

        ax_table, ax_json, ax_notes = bottom.subplots(1, 3, gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})
        self._duration_table(ax_table)
        self._example_document(ax_json)
        self._notes(ax_notes)

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save(fig, path, show)
        return path

    def _duration_table(self, ax) -> None:
        ax.axis("off")
        ax.set_title("Activity duration model (days, mean ± Gaussian σ)", fontsize=11)
        names = [v.name for v in self.scenario.variants]
        rows = []
        for key, activity in self.scenario.activities.items():
            cells = [str(v.durations[key]) if key in v.durations else "—" for v in self.scenario.variants]
            rows.append([activity.title, *cells])
        lag = self.scenario.handoff_lag
        for key in dict.fromkeys(k for v in self.scenario.variants for k in v.repetitions):
            title = self.scenario.activities[key].title
            rows.append([f"{title.split()[0]} rework (each)",
                         *[str(v.repetitions[key].duration) if key in v.repetitions else "—"
                           for v in self.scenario.variants]])
            rows.append(["P(1 / 2 / 3 reworks)",
                         *[" / ".join(f"{p:.0%}" for p in v.repetitions[key].probabilities[1:])
                           if key in v.repetitions else "—" for v in self.scenario.variants]])
        rows.append(["Hand-off lag (per edge)", *[str(lag)] * len(names)])
        rows.append(["Nominal lead time", *[f"≈ {v.nominal_lead_time(lag.mean):.0f} d"
                                            for v in self.scenario.variants]])
        if any(v.repetitions for v in self.scenario.variants):
            rows.append(["… with 1 / 2 / 3 reworks", *[self._rework_lead_times(v, lag.mean)
                                                        for v in self.scenario.variants]])
        table = ax.table(cellText=rows, colLabels=["Activity", *[f"Variant {n}" for n in names]],
                         loc="center", cellLoc="center", colLoc="center",
                         colWidths=[0.42, 0.29, 0.29])
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        table.scale(1.0, 1.7)
        for (r, _), cell in table.get_celld().items():
            if r == 0 or r >= len(rows) - 1:
                cell.set_text_props(fontweight="bold")
                cell.set_facecolor("#eef3f8")

    @staticmethod
    def _rework_lead_times(variant, lag: float) -> str:
        if not variant.repetitions:
            return "—"
        key, repetition = next(iter(variant.repetitions.items()))
        times = [variant.nominal_lead_time(lag, {key: k}) for k in range(1, len(repetition.probabilities))]
        return " / ".join(f"{t:.0f}" for t in times) + " d"

    def _example_document(self, ax) -> None:
        ax.axis("off")
        ax.set_title("One node = one JSON document (example)", fontsize=11)
        generator = DocumentGenerator(self.scenario, seed=7)
        variant = max(self.scenario.variants, key=lambda v: len(v.activities))
        documents = generator.generate_project("PRJ-00042", variant)
        example = max(documents, key=lambda d: len(d["depends_on"]))
        example["depends_on"] = [d[:13] + "…" for d in example["depends_on"]]
        example["document_id"] = example["document_id"][:13] + "…"
        ax.text(0.0, 0.97, json.dumps(example, indent=2, ensure_ascii=False), family="monospace",
                fontsize=8.6, va="top", ha="left", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.6", fc="#f7f7f7", ec="#bbbbbb"))

    def _notes(self, ax) -> None:
        ax.axis("off")
        ax.set_title("How to read the graphs", fontsize=11)
        weights = " + ".join(f"{v.name}={v.weight:.1f}" for v in self.scenario.variants)
        text = "\n".join([
            "• Node = activity type; each project creates one",
            "  document per activity with start_time / end_time.",
            "• Edge = dependency (document.depends_on). All",
            "  predecessors must be finished (AND join).",
            "• Edge weight = unit flow: one project pushes mass 1",
            "  from start to end, forks split it evenly. Every cut",
            "  sums to 1, so the pool is a linear combination:",
            "      overall = A · graph I + B · graph II",
            f"  with {weights} → stage weights 0.8 / 0.2.",
            "• Graph I (A, improved): one precondition for the frame.",
            "• Graph II (B, legacy): frame waits for foundation AND",
            "  the long utility connection → later delivery.",
            *self._rework_notes(),
            f"• Data set: ≈{self.target_documents} JSON documents in .data/documents",
            "  → lead-time density is bimodal (A vs B) with a",
            "  long right tail caused by rework.",
        ])
        ax.text(0.0, 0.97, text, fontsize=9.6, va="top", ha="left", transform=ax.transAxes,
                linespacing=1.45)

    def _rework_notes(self) -> list[str]:
        if not any(v.repetitions for v in self.scenario.variants):
            return []
        return [
            "• Disturbance ↺: a failed acceptance test forces a",
            "  rework document (same activity, depends on the",
            "  previous attempt) → extra variants B+1, B+2, B+3.",
        ]
