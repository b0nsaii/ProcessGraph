"""Matplotlib rendering of :class:`ProcessGraph` objects."""

from __future__ import annotations

import math

from collections.abc import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from graphflow.core.graph import ProcessGraph

PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")


def default_label(node: str) -> str:
    """'utility_connections' -> 'Utility\\nconnections'."""
    words = node.replace("_", " ").split()
    if not words:
        return node
    words[0] = words[0].capitalize()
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
        return positions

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

        xs = [p[0] for p in positions.values()] or [0.0]
        ys = [p[1] for p in positions.values()] or [0.0]
        ax.set_xlim(min(xs) - self.NODE_W / 2 - 0.2, max(xs) + self.NODE_W / 2 + 0.2)
        ax.set_ylim(min(min(ys), -self.Y_STEP / 2) - self.NODE_H / 2 - 0.5,
                    max(max(ys), self.Y_STEP / 2) + self.NODE_H / 2 + 0.2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#999999")
        if title:
            ax.set_title(title, fontsize=self.font_size + 2)


class DecompositionPlot:
    """Renders ``overall = w1 * G1 + w2 * G2 + ...`` like the hand-drawn template."""

    def __init__(self, plotter_factory: Callable[[str], DagPlotter] | None = None) -> None:
        self.plotter_factory = plotter_factory or (lambda color: DagPlotter(color=color))

    def draw(
        self,
        container: Figure | SubFigure,
        overall: ProcessGraph,
        overall_title: str,
        terms: Sequence[tuple[str, float, ProcessGraph]],
        node_notes: Mapping[str, Mapping[str, str]] | None = None,
    ) -> list[Axes]:
        """``terms`` holds (label, weight, graph); ``node_notes`` is keyed by panel label."""
        node_notes = node_notes or {}
        ratios = [1.0]
        for _ in terms:
            ratios += [0.16, 1.0]
        grid = container.add_gridspec(1, len(ratios), width_ratios=ratios, wspace=0.02)
        axes = []

        ax = container.add_subplot(grid[0, 0])
        self.plotter_factory("#333333").draw(overall, ax, overall_title, node_notes.get("overall"))
        axes.append(ax)

        for i, (label, weight, graph) in enumerate(terms):
            op = container.add_subplot(grid[0, 1 + 2 * i])
            op.axis("off")
            op.text(0.5, 0.5, "=" if i == 0 else "+", fontsize=26, ha="center", va="center")
            ax = container.add_subplot(grid[0, 2 + 2 * i])
            plotter = self.plotter_factory(PALETTE[i % len(PALETTE)])
            plotter.draw(graph, ax, f"{weight:.2f} · {label}", node_notes.get(label))
            axes.append(ax)
        return axes


def save(fig: Figure, path, show: bool = False) -> None:
    fig.savefig(path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
