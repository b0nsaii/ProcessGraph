import ast
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from graphflow.analysis import ProcessGraphModel
from graphflow.analytics import LeadTimeAnalytics, MonteCarloGraphEstimator
from graphflow.analytics.estimators import EmpiricalKDEEstimator
from graphflow.core import ProcessGraph, base_activity, occurrence
from graphflow.generation import DocumentGenerator, DocumentWriter, default_scenario

PACKAGE = Path(__file__).resolve().parents[1] / ".src" / "graphflow"


# ------------------------------------------------------------------ core graph
def test_unit_flow_matches_sketch_semantics():
    graph_ii = ProcessGraph([("s", "u"), ("s", "l"), ("u", "m"), ("l", "m"), ("m", "e")]).unit_flow()
    assert graph_ii.edges == {("s", "u"): 0.5, ("s", "l"): 0.5, ("u", "m"): 0.5, ("l", "m"): 0.5, ("m", "e"): 1.0}
    graph_i = ProcessGraph([("s", "u"), ("u", "m"), ("m", "e")]).unit_flow()
    overall = 0.6 * graph_i + 0.4 * graph_ii
    assert overall.weight("s", "u") == pytest.approx(0.8)
    assert overall.weight("s", "l") == pytest.approx(0.2)
    assert overall.weight("m", "e") == pytest.approx(1.0)


def test_cycle_is_rejected():
    with pytest.raises(ValueError):
        ProcessGraph([("a", "b"), ("b", "a")]).topological_order()


def test_occurrence_keys_unroll_repetitions():
    variant = default_scenario().variants[1]
    graph = variant.graph({"utility_connections": 2})
    assert graph.successors("utility_connections") == ("utility_connections#2",)
    assert graph.successors("utility_connections#3") == ("structural_frame",)
    assert (base_activity("utility_connections#3"), occurrence("utility_connections#3")) == ("utility_connections", 3)


# ------------------------------------------------------------------ generation
def _make_dataset(tmp_path_factory, rework: bool):
    directory = tmp_path_factory.mktemp("data") / "documents"
    scenario = default_scenario(rework=rework)
    result = DocumentGenerator(scenario, seed=1).generate(2500)
    DocumentWriter(directory).write(result, scenario, seed=1)
    return directory, result


@pytest.fixture(scope="module")
def clean_dataset(tmp_path_factory):
    """Pure A/B mixture without disturbances."""
    return _make_dataset(tmp_path_factory, rework=False)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Default data: A/B mixture with utility-connection rework in B."""
    return _make_dataset(tmp_path_factory, rework=True)


def test_generated_documents_are_valid_and_respect_dependencies(dataset):
    directory, result = dataset
    files = list(directory.glob("*.json"))
    assert len(files) == len(result.documents) >= 2500
    docs = {d["document_id"]: d for d in (json.loads(f.read_text()) for f in files)}
    for doc in docs.values():
        start, end = datetime.fromisoformat(doc["start_time"]), datetime.fromisoformat(doc["end_time"])
        assert end > start
        for dep in doc["depends_on"]:
            assert datetime.fromisoformat(docs[dep]["end_time"]) <= start
    assert not (directory / DocumentWriter.MANIFEST_NAME).exists()  # manifest kept outside


def test_rework_documents_depend_on_previous_attempt(dataset):
    directory, result = dataset
    docs = {d["document_id"]: d for d in result.documents}
    rework = [d for d in docs.values() if "remarks" in d]
    assert rework and all(d["activity"] == "utility_connections" for d in rework)
    for doc in rework:
        assert [docs[p]["activity"] for p in doc["depends_on"]] == ["utility_connections"]
    assert any(name.startswith("B+3") for name in result.project_variants.values())


# -------------------------------------------------------------------- analysis
def test_analysis_never_imports_generation():
    for folder in ("analysis", "analytics", "core"):
        for path in (PACKAGE / folder).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                assert not any("generation" in n for n in names), f"{path} imports generation"


def test_model_recovers_structure_and_weights(clean_dataset):
    directory, result = clean_dataset
    model = ProcessGraphModel.from_directory(directory)
    assert len(model.flows) == len(result.project_variants)
    assert [v.label for v in model.variants] == ["A", "B"]
    assert model.reconstruction_error() < 1e-9
    assert not model.has_rework

    truth = default_scenario(rework=False)
    counts = result.variant_counts
    assert model.variant("A").weight == pytest.approx(counts["A"] / sum(counts.values()))
    assert model.overall_graph.max_abs_difference(truth.expected_overall_graph()) < 0.05
    for discovered, expected in zip(model.variants, truth.variants):
        assert discovered.graph.structure == expected.graph().structure


def test_model_discovers_rework_variants(dataset):
    directory, result = dataset
    model = ProcessGraphModel.from_directory(directory)
    assert len(model.flows) == len(result.project_variants)
    assert model.reconstruction_error() < 1e-9 and model.has_rework

    truth = default_scenario()
    expected = {e.graph.structure: e for e in truth.expanded_variants()}
    discovered = {v.graph.structure: v for v in model.variants}
    assert set(discovered) <= set(expected)
    for structure, variant in expected.items():
        if variant.weight > 0.02:
            assert structure in discovered, variant.name
            assert discovered[structure].weight == pytest.approx(variant.weight, abs=0.04)
    assert model.overall_graph.max_abs_difference(truth.expected_overall_graph()) < 0.05

    # rework variants are grouped with their base path B; A stays alone
    families = {base: [m.label for m in members] for base, members in model.families.items()}
    assert families["A"] == ["A"] and len(families["B"]) >= 3
    assert model.extra_repetitions(families["B"][1]) == {"utility_connections": 1}
    assert sum(model.no_rework_weights().values()) == pytest.approx(1.0)


def test_lead_time_density_is_bimodal(clean_dataset):
    directory, _ = clean_dataset
    model = ProcessGraphModel.from_directory(directory)
    result = LeadTimeAnalytics(model).run()
    for curve in result.curves:
        assert len(curve.modes) == 2, curve.estimator.name
    a, b = model.variant("A").lead_times, model.variant("B").lead_times
    modes = result.curve(EmpiricalKDEEstimator).modes
    assert modes[0] == pytest.approx(np.median(a), abs=1.5)
    assert modes[1] == pytest.approx(np.median(b), abs=1.5)
    mc = result.curve(MonteCarloGraphEstimator)
    assert np.trapezoid(mc.pdf, result.grid) == pytest.approx(1.0, abs=0.02)


def test_rework_shifts_lead_time(dataset):
    directory, _ = dataset
    model = ProcessGraphModel.from_directory(directory)
    result = LeadTimeAnalytics(model).run()
    modes = result.curve(EmpiricalKDEEstimator).modes
    assert len(modes) >= 2
    assert modes[0] == pytest.approx(np.median(model.variant("A").lead_times), abs=1.5)
    assert modes[1] == pytest.approx(np.median(model.variant("B").lead_times), abs=1.5)

    rework = result.rework
    assert rework.detected and 0.05 < rework.rework_share < 0.2
    deltas = [m.delta_median for m in rework.families["B"]]
    assert deltas[0] == 0 and all(d2 > d1 + 5 for d1, d2 in zip(deltas, deltas[1:]))
    assert rework.no_rework.mean < rework.actual.mean
    assert rework.no_rework.p90 < rework.actual.p90 - 2


def test_what_if_scenario_is_unimodal(dataset):
    directory, _ = dataset
    model = ProcessGraphModel.from_directory(directory)
    estimator = MonteCarloGraphEstimator(weights={"A": 1.0}, n_samples=5000).fit(model)
    grid = np.linspace(30, 80, 400)
    assert len(estimator.modes(grid)) == 1


def test_visualization_writes_figures(dataset, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    directory, _ = dataset
    paths = LeadTimeAnalytics(ProcessGraphModel.from_directory(directory)).visualize(tmp_path)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert {p.name for p in paths} >= {"process_graph_model.png", "rework_impact.png"}
