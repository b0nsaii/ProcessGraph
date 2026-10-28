"""Matplotlib rendering of :class:`ProcessGraph` objects."""

from __future__ import annotations

import math

from collections.abc import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from graphflow.core.graph import ProcessGraph, base_activity, occurrence

PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")


def default_label(node: str) -> str:
    """'utility_connections' -> 'Utility\\nconnections', 'utility_connections#2' -> '... #2'."""
    words = base_activity(node).replace("_", " ").split()
    if not words:
        return node
    words[0] = words[0].capitalize()
    k = occurrence(node)
    if k > 1:
        words[-1] += f" #{k}"
    return "\n".join(words)


class DagPlotter:
    """Draws a layered DAG with weighted edges onto a matplotlib axis."""

    NODE_W = 1.6
    NODE_H = 1.0
    X_STEP = 2.8
    Y_STEP = 1.8

    def __init__(
        self,
        label: Callable[[str], str] = default_label,
        color: str = PALETTE[0],
        node_face: str = "#f4f8fc",
        font_size: float = 7.2,
    ) -> None:
        self.label = label
        self.color = color
        self.node_face = node_face
        self.font_size = font_size

    def layout(self, graph: ProcessGraph) -> dict[str, tuple[float, float]]:
        layers = graph.layers()
        by_layer: dict[int, list[str]] = {}
        for node, layer in layers.items():
            by_layer.setdefault(layer, []).append(node)
        positions: dict[str, tuple[float, float]] = {}
        for layer, nodes in by_layer.items():
            # heaviest node on top, ties broken alphabetically for stable output
            nodes.sort(key=lambda n: (-round(graph.inflow(n), 9), n))
            offset = (len(nodes) - 1) / 2
            for i, node in enumerate(nodes):
                positions[node] = (layer * self.X_STEP, (offset - i) * self.Y_STEP)
        # repetitions (activity#k) stay on the row of their first occurrence
        for node, (x, _) in positions.items():
            if occurrence(node) > 1 and base_activity(node) in positions:
                positions[node] = (x, positions[base_activity(node)][1])
        return positions

    def extent(self, graph: ProcessGraph) -> tuple[float, float]:
        """(width, height) in data units of the drawing produced by :meth:`draw`."""
        x0, x1, y0, y1 = self._limits(self.layout(graph))
        return x1 - x0, y1 - y0

    def _limits(self, positions) -> tuple[float, float, float, float]:
        xs = [p[0] for p in positions.values()] or [0.0]
        ys = [p[1] for p in positions.values()] or [0.0]
        return (min(xs) - self.NODE_W / 2 - 0.2, max(xs) + self.NODE_W / 2 + 0.2,
                min(min(ys), -self.Y_STEP / 2) - self.NODE_H / 2 - 0.5,
                max(max(ys), self.Y_STEP / 2) + self.NODE_H / 2 + 0.2)

    def annotate_loop(self, ax: Axes, graph: ProcessGraph, node: str, text: str) -> None:
        """Dashed self-loop below ``node`` (e.g. a rework loop of the generative model)."""
        x, y = self.layout(graph)[node]
        bottom = y - self.NODE_H / 2
        ax.add_patch(FancyArrowPatch((x - 0.35, bottom - 0.02), (x + 0.35, bottom - 0.02),
                                     connectionstyle="arc3,rad=0.9", arrowstyle="-|>", mutation_scale=10,
                                     color="#d62728", lw=1.2, ls="--", zorder=5))
        ax.text(x + 0.5, bottom - 0.25, text, ha="left", va="center", fontsize=self.font_size,
                color="#d62728", fontweight="bold", zorder=5)

    def draw(
        self,
        graph: ProcessGraph,
        ax: Axes,
        title: str | None = None,
        node_notes: Mapping[str, str] | None = None,
        start_end_tags: bool = True,
    ) -> None:
        positions = self.layout(graph)
        patches = {}
        for node, (x, y) in positions.items():
            patch = FancyBboxPatch(
                (x - self.NODE_W / 2, y - self.NODE_H / 2), self.NODE_W, self.NODE_H,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=self.node_face, edgecolor=self.color, linewidth=1.4, zorder=3,
            )
            ax.add_patch(patch)
            patches[node] = patch
            ax.text(x, y + (0.12 if node_notes and node in node_notes else 0), self.label(node),
                    ha="center", va="center", fontsize=self.font_size, zorder=4)
            if node_notes and node in node_notes:
                ax.text(x, y - self.NODE_H / 2 + 0.16, node_notes[node], ha="center", va="center",
                        fontsize=self.font_size - 1.5, color="#555555", zorder=4)

        for (source, target), weight in graph.edges.items():
            arrow = FancyArrowPatch(
                positions[source], positions[target],
                patchA=patches[source], patchB=patches[target],
                arrowstyle="-|>", mutation_scale=12, color=self.color,
                linewidth=0.8 + 3.0 * weight, alpha=0.35 + 0.65 * min(weight, 1.0), zorder=2,
            )
            ax.add_patch(arrow)
            (x0, y0), (x1, y1) = positions[source], positions[target]
            nx, ny = -(y1 - y0), x1 - x0  # normal of the edge, flipped to point upwards
            norm = math.hypot(nx, ny) or 1.0
            nx, ny = (nx / norm, ny / norm) if ny >= 0 else (-nx / norm, -ny / norm)
            ax.text((x0 + x1) / 2 + 0.22 * nx, (y0 + y1) / 2 + 0.22 * ny, f"{weight:.2f}", ha="center", va="center",
                    fontsize=self.font_size, color=self.color, fontweight="bold", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6))

        if start_end_tags and positions:
            for nodes, tag in ((graph.sources(), "start"), (graph.sinks(), "end")):
                for node in nodes:
                    x, y = positions[node]
                    ax.text(x, y - self.NODE_H / 2 - 0.18, tag, ha="center", va="top",
                            fontsize=self.font_size, style="italic", color="#444444")

        x0, x1, y0, y1 = self._limits(positions)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#999999")
        if title:
            ax.set_title(title, fontsize=self.font_size + 2)


class DecompositionPlot:
    """Renders ``overall = w1 * G1 + w2 * G2 + ...`` like the hand-drawn template.

    Panels share one scale (inches per data unit) and are packed greedily into
    rows of at most ``max_row_width`` inches; continuation rows start with "+".
    """

    OPERATOR_WIDTH = 0.45  # inches
    TITLE_HEIGHT = 0.42  # inches

    def __init__(
        self,
        plotter_factory: Callable[[str], DagPlotter] | None = None,
        scale: float = 0.58,
        max_row_width: float = 24.0,
    ) -> None:
        self.plotter_factory = plotter_factory or (lambda color: DagPlotter(color=color))
        self.scale = scale
        self.max_row_width = max_row_width

    def _panels(self, overall, overall_title, terms):
        panels = [(None, overall_title, overall, "#333333", "overall")]
        for i, (label, weight, graph) in enumerate(terms):
            panels.append(("=" if i == 0 else "+", f"{weight:.2f} · {label}", graph,
                           PALETTE[i % len(PALETTE)], label))
        return panels

    def _rows(self, panels) -> list[list]:
        rows, width = [[]], 0.0
        for panel in panels:
            w = self.plotter_factory(panel[3]).extent(panel[2])[0] * self.scale
            needed = w + (self.OPERATOR_WIDTH if panel[0] else 0.0)
            if rows[-1] and width + needed > self.max_row_width:
                rows.append([])
                width = 0.0
            rows[-1].append((panel, w))
            width += needed
        return rows

    def _panel_height(self, panels) -> float:
        return max(self.plotter_factory(p[3]).extent(p[2])[1] for p in panels) * self.scale

    def figure_size(self, overall: ProcessGraph, terms) -> tuple[float, float]:
        """Size (inches) that renders the decomposition at ``scale`` without distortion."""
        panels = self._panels(overall, "", terms)
        rows = self._rows(panels)
        width = max(sum(w + (self.OPERATOR_WIDTH if p[0] else 0.0) for p, w in row) for row in rows)
        return width + 0.3, len(rows) * (self._panel_height(panels) + self.TITLE_HEIGHT)

    def draw(
        self,
        container: Figure | SubFigure,
        overall: ProcessGraph,
        overall_title: str,
        terms: Sequence[tuple[str, float, ProcessGraph]],
        node_notes: Mapping[str, Mapping[str, str]] | None = None,
    ) -> list[Axes]:
        """``terms`` holds (label, weight, graph); ``node_notes`` is keyed by panel label.

        Returns the graph axes in panel order (overall first)."""
        node_notes = node_notes or {}
        panels = self._panels(overall, overall_title, terms)
        rows = self._rows(panels)
        height = self._panel_height(panels)
        row_figs = container.subfigures(len(rows), 1) if len(rows) > 1 else [container]
        total = max(sum(w + (self.OPERATOR_WIDTH if p[0] else 0.0) for p, w in row) for row in rows)
        axes = []
        for row_fig, row in zip(row_figs, rows):
            ratios, kinds = [], []
            for panel, w in row:
                if panel[0]:
                    ratios.append(self.OPERATOR_WIDTH)
                    kinds.append(panel[0])
                ratios.append(w)
                kinds.append(panel)
            ratios.append(max(total - sum(ratios), 1e-3))  # left-align rows
            kinds.append(None)
            grid = row_fig.add_gridspec(1, len(ratios), width_ratios=ratios, wspace=0.0,
                                        left=0.0, right=1.0, top=height / (height + self.TITLE_HEIGHT),
                                        bottom=0.0)
            for column, kind in enumerate(kinds):
                if kind is None:
                    continue
                ax = row_fig.add_subplot(grid[0, column])
                if isinstance(kind, str):
                    ax.axis("off")
                    ax.text(0.5, 0.5, kind, fontsize=26, ha="center", va="center")
                    continue
                _, title, graph, color, key = kind
                self.plotter_factory(color).draw(graph, ax, title, node_notes.get(key))
                axes.append(ax)
        return axes


def save(fig: Figure, path, show: bool = False) -> None:
    fig.savefig(path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
