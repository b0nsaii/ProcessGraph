"""Clean, annotated rendition of the hand-drawn template sketch."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from graphflow.core.plotting import DecompositionPlot, save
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
        DecompositionPlot().draw(top, self.scenario.expected_overall_graph(),
                                 "overall (pool of all flows)", terms, notes)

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
        rows.append(["Hand-off lag (per edge)", *[str(lag)] * len(names)])
        rows.append(["Nominal lead time", *[f"≈ {v.nominal_lead_time(lag.mean):.0f} d"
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
            f"• Data set: ≈{self.target_documents} JSON documents in .data/documents",
            "  → expected lead-time density is bimodal (A vs B).",
        ])
        ax.text(0.0, 0.97, text, fontsize=9.6, va="top", ha="left", transform=ax.transAxes,
                linespacing=1.45)
