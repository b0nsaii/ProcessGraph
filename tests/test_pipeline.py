import ast
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from graphflow.analysis import ProcessGraphModel
from graphflow.analytics import LeadTimeAnalytics, MonteCarloGraphEstimator
from graphflow.analytics.estimators import EmpiricalKDEEstimator
from graphflow.core import ProcessGraph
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


# ------------------------------------------------------------------ generation
@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    directory = tmp_path_factory.mktemp("data") / "documents"
    scenario = default_scenario()
    result = DocumentGenerator(scenario, seed=1).generate(2500)
    DocumentWriter(directory).write(result, scenario, seed=1)
    return directory, result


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


# -------------------------------------------------------------------- analysis
def test_analysis_never_imports_generation():
    for folder in ("analysis", "analytics", "core"):
        for path in (PACKAGE / folder).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                assert not any("generation" in n for n in names), f"{path} imports generation"


def test_model_recovers_structure_and_weights(dataset):
    directory, result = dataset
    model = ProcessGraphModel.from_directory(directory)
    assert len(model.flows) == len(result.project_variants)
    assert [v.label for v in model.variants] == ["A", "B"]
    assert model.reconstruction_error() < 1e-9

    truth = default_scenario()
    counts = result.variant_counts
    assert model.variant("A").weight == pytest.approx(counts["A"] / sum(counts.values()))
    assert model.overall_graph.max_abs_difference(truth.expected_overall_graph()) < 0.05
    for discovered, expected in zip(model.variants, truth.variants):
        assert discovered.graph.structure == expected.graph().structure


def test_lead_time_density_is_bimodal(dataset):
    directory, _ = dataset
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
