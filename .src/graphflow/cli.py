"""Command line entry point: ``graphflow {template,generate,analyze,all}``."""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_DATA = Path(".data/documents")
DEFAULT_FIGS = Path(".figs")


def _configure_backend(show: bool) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")


def _parse_weights(items: list[str] | None) -> list[dict[str, float]]:
    """``["A=1", "A=0.5,B=0.5"]`` -> ``[{"A": 1.0}, {"A": 0.5, "B": 0.5}]``."""
    scenarios = []
    for item in items or []:
        pairs = (p.split("=") for p in item.split(","))
        scenarios.append({k.strip(): float(v) for k, v in pairs})
    return scenarios


def cmd_template(args: argparse.Namespace) -> None:
    _configure_backend(args.show)
    from graphflow.generation import default_scenario
    from graphflow.generation.template import TemplateFigure

    path = TemplateFigure(default_scenario(args.weight_a, rework=not args.no_rework), args.documents).render(
        args.figs / "template.png", show=args.show)
    print(f"Template figure written to {path}")


def cmd_generate(args: argparse.Namespace) -> None:
    from graphflow.generation import DocumentGenerator, DocumentWriter, default_scenario

    scenario = default_scenario(args.weight_a, rework=not args.no_rework)
    result = DocumentGenerator(scenario, seed=args.seed).generate(args.documents)
    writer = DocumentWriter(args.data)
    writer.write(result, scenario, args.seed)
    print(f"Wrote {len(result.documents)} documents for {len(result.project_variants)} projects "
          f"{result.variant_counts} to {args.data}")
    print(f"Ground-truth manifest (not used by the analysis): {writer.manifest_path}")


def cmd_analyze(args: argparse.Namespace) -> None:
    _configure_backend(args.show)
    from graphflow.analysis import ProcessGraphModel
    from graphflow.analytics import LeadTimeAnalytics, MonteCarloGraphEstimator

    model = ProcessGraphModel.from_directory(args.data, min_variant_share=args.min_variant_share)
    print(model.summary())
    estimators = LeadTimeAnalytics.default_estimators(model)
    estimators += [MonteCarloGraphEstimator(weights=w) for w in _parse_weights(args.what_if)]
    analytics = LeadTimeAnalytics(model, estimators)
    print(analytics.run().report())
    if not args.no_plots:
        for path in analytics.visualize(args.figs, show=args.show):
            print(f"Figure written to {path}")


def cmd_all(args: argparse.Namespace) -> None:
    cmd_template(args)
    cmd_generate(args)
    cmd_analyze(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="graphflow", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=DEFAULT_DATA, help="document folder (default: %(default)s)")
    common.add_argument("--figs", type=Path, default=DEFAULT_FIGS, help="figure folder (default: %(default)s)")
    common.add_argument("--show", action="store_true", help="open figures interactively")

    gen = argparse.ArgumentParser(add_help=False)
    gen.add_argument("--documents", type=int, default=5000, help="target number of documents")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--weight-a", type=float, default=0.6, help="mixture weight of graph I (A)")
    gen.add_argument("--no-rework", action="store_true",
                     help="disable the utility-connection rework disturbance (pure A/B data)")

    ana = argparse.ArgumentParser(add_help=False)
    ana.add_argument("--min-variant-share", type=float, default=0.0,
                     help="drop topologies rarer than this share (noise filter)")
    ana.add_argument("--what-if", action="append", metavar="A=1.0[,B=0.0]",
                     help="extra Monte Carlo scenario with overridden variant weights (repeatable)")
    ana.add_argument("--no-plots", action="store_true", help="skip visualisation")

    sub.add_parser("template", parents=[common, gen], help="render the annotated template figure").set_defaults(
        func=cmd_template)
    sub.add_parser("generate", parents=[common, gen], help="generate JSON documents").set_defaults(
        func=cmd_generate)
    sub.add_parser("analyze", parents=[common, ana], help="model the graph + lead-time analytics").set_defaults(
        func=cmd_analyze)
    sub.add_parser("all", parents=[common, gen, ana], help="template + generate + analyze").set_defaults(
        func=cmd_all)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
