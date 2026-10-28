# graphflow – document-graph sandbox

A sandbox that generates synthetic construction-project documents (JSON),
learns the underlying **process graph** from those documents alone, and runs
**time-to-delivery analytics** on top of the learned graph.

![template](.figs/template.png)

The hand-drawn template reads: *the pool of all flows is a linear combination
of sub-graphs* – `overall = A · graph I + B · graph II`. Each node is an
activity (one JSON document per project), each edge a dependency.

| Variant | Graph | Meaning |
|---|---|---|
| **A** (improved, weight 0.6) | site prep → foundation → frame → handover | utilities integrated into the foundation – the frame has **one** precondition |
| **B** (legacy, weight 0.4) | site prep → {foundation, utility connections} → frame → handover | the frame waits for **both** preconditions (AND join), and the utility connection takes long |

---

## Quick start

```bash
uv sync                                   # install deps + the graphflow package (.src layout)
uv run graphflow all                      # template figure + ~5000 documents + analysis + figures
```

Individual workflows:

```bash
uv run graphflow template                 # -> .figs/template.png (annotated version of the sketch)
uv run graphflow generate --documents 5000 --seed 42 --weight-a 0.6
                                          # -> .data/documents/*.json + .data/generation_manifest.json
uv run graphflow analyze                  # learn graph + density estimates, print report, write figures
uv run graphflow analyze --what-if A=1    # add a Monte Carlo what-if (only improved process)
uv run graphflow analyze --show           # open the figures interactively
uv run graphflow analyze --no-plots       # report only
uv run pytest                             # test suite
```

Common options: `--data` (document folder, default `.data/documents`),
`--figs` (figure folder, default `.figs`), `--min-variant-share` (ignore rare
topologies as noise). `python -m graphflow …` works too.

---

## Project layout

```
.src/graphflow/
├── core/            domain-neutral, shared by both sides
│   ├── graph.py       ProcessGraph – weighted DAG, unit-flow weights, linear combination (+, *)
│   └── plotting.py    DagPlotter, DecompositionPlot ("overall = w·G1 + w·G2" figures)
├── generation/      ground truth – ONLY used to create data
│   ├── scenario.py    GaussianDuration, Activity, ProcessVariant, ProcessScenario, default_scenario()
│   ├── generator.py   DocumentGenerator (simulates projects), DocumentWriter (JSON + manifest)
│   └── template.py    TemplateFigure (clean, annotated rendition of the sketch)
├── analysis/        learns from JSON only – never imports `generation`
│   ├── documents.py   ActivityDocument, DocumentRepository (load + validate *.json)
│   ├── flows.py       Flow (one project instance), FlowExtractor (link-based grouping)
│   └── model.py       ProcessGraphModel, DiscoveredVariant (overall graph + decomposition)
├── analytics/       time-to-delivery density on top of the learned model
│   ├── estimators.py  LeadTimeDensityEstimator (ABC) + EmpiricalKDE / VariantMixture / MonteCarloGraph
│   ├── report.py      LeadTimeAnalytics facade, AnalyticsResult, LeadTimeStatistics
│   └── visualization.py AnalyticsVisualizer (figures)
└── cli.py           `graphflow` command
tests/test_pipeline.py
.data/               generated documents (+ ground-truth manifest)
.figs/               generated figures
```

**Isolation guarantee:** `analysis`, `analytics` and `core` never import
`generation` (enforced by `test_analysis_never_imports_generation`). The
ground-truth manifest is written *next to* the document folder, so the
analysis – which only reads `<data>/*.json` – never sees it.

---

## Workflow 1 – data generation (`generation`)

### Document schema (one file per activity instance, `.data/documents/<document_id>.json`)

```json
{
  "document_id": "DOC-000b86cc-387b-4968-aaa5-7152296985d2",
  "document_type": "activity_record",
  "project_id": "PRJ-00723",
  "activity": "foundation_works",
  "title": "Foundation works",
  "trade": "concrete",
  "contractor": "Fundamenta Bau",
  "depends_on": ["DOC-af94902d-a0c9-4ebc-9053-7fde249063b7"],
  "start_time": "2025-07-23T17:20:58",
  "end_time": "2025-08-08T01:10:58",
  "status": "completed"
}
```

`depends_on` holds the document ids of all predecessor activities – these links
are the edges of the graph.

### Duration model (days)

| Activity | Variant A | Variant B |
|---|---|---|
| Site preparation | 6 ± 1 | 6 ± 1 |
| Foundation works | **16 ± 1.5** (incl. integrated utilities) | **14 ± 1.5** |
| Utility connections | – | **30 ± 2.5** |
| Structural frame | 18 ± 2 | 18 ± 2 |
| Inspection & handover | 4 ± 0.75 | 4 ± 0.75 |
| Hand-off lag per edge | 1 ± 0.5 | 1 ± 0.5 |
| **Nominal lead time** | **≈ 47** | **≈ 61** |

Durations are `N(mean, σ)` truncated at a minimum (`GaussianDuration`). The
activities that differ between A and B (integrated foundation vs. separate
foundation + utility connections) have different time spans, so the path a
project takes decides its delivery time.

### Scheduling

`DocumentGenerator` repeatedly samples a variant with probability = its weight
and simulates one project: the project starts at a random date within three
years; each activity starts when **all** predecessors are finished plus a
hand-off lag and ends after a sampled duration. Whole projects are generated
until the target document count is reached (5000 → ~1130 projects, 4 documents
per A-project, 5 per B-project).

---

## Workflow 2 – graph modelling (`analysis`)

1. **Load** – `DocumentRepository` reads and validates every `*.json`
   (missing fields, `end < start` are reported in `model.issues`, not fatal).
2. **Flows** – `FlowExtractor` groups documents into flows = weakly connected
   components of the `depends_on` link graph (union-find; `project_id` is not
   used). Dangling links are reported.
3. **Per-flow graph** – each `Flow` maps documents to an activity-type graph and
   computes its **unit-flow** weights.
4. **Overall graph** – mean of all per-flow unit-flow graphs.
5. **Decomposition** – flows with identical topology form a
   `DiscoveredVariant`; its weight is its share of flows. Labels A, B, … are
   assigned by descending weight. By construction
   `overall == Σ weight_k · graph_k` (reconstruction error ≈ 1e-14).

### Edge-weight semantics: unit flow

Every project pushes one unit of "flow" from start to end; a fork splits it
evenly, a join adds it up. That reproduces the sketch exactly: graph I has
1.0 everywhere, graph II has 0.5 / 0.5 on both parallel branches, every cut
sums to 1, and mixtures are plain linear combinations. With A = 0.6, B = 0.4
the overall graph is 0.8 / 0.2 on **both** stages.

> Note: the sketch shows 0.9 / 0.1 on the second stage. Under any consistent
> linear combination this is impossible – those edges carry identical weights
> to the first-stage edges in both sub-graphs (1.0 in I, 0.5 in II), so they
> must mix to the same 0.8 / 0.2.

`model.occurrence_probability()` gives the complementary view
P(edge appears in a project) (1.0 / 0.4 here).

---

## Workflow 3 – analytics (`analytics`)

Lead time per flow = last `end_time` − first `start_time`.
`LeadTimeAnalytics(model).run()` fits all estimators on a common grid and
reports statistics and density modes; `.visualize(dir, show=False)` renders
the figures. Estimators share the `LeadTimeDensityEstimator` base class
(`fit(model)`, `pdf(grid)`, `components(grid)`, `modes(grid)`):

| Estimator | Idea |
|---|---|
| `EmpiricalKDEEstimator` | Gaussian KDE of all observed lead times – graph-agnostic baseline |
| `VariantMixtureEstimator` | `Σ w_k · KDE_k` over the discovered variants – shows each variant's component |
| `MonteCarloGraphEstimator` | simulates schedules on each learned variant graph, bootstrapping observed activity durations and start delays (measured from the *last* finishing predecessor, so AND-join waiting is not double counted). Supports what-if weights, e.g. `{"A": 1.0}` |

Typical output (seed 42):

```
Decomposition: overall = 0.590·A + 0.410·B
Lead time (days)           n     mean    std    P10    P50    P90
  variant A               669    47.0    2.9   43.5   47.1   50.8
  variant B               465    60.8    3.6   56.2   60.9   65.5
Density modes:
  Empirical KDE (all flows)          46.9 d, 60.8 d
  Monte Carlo graph simulation       46.6 d, 60.7 d
```

### Figures (`.figs/`)

| File | Content |
|---|---|
| `template.png` | annotated rendition of the sketch (ground-truth scenario) |
| `process_graph_model.png` | graph learned from the documents: overall = w_A · A + w_B · B, with observed durations per node |
| `lead_time_density.png` | histogram, the bimodal density estimates, variant components, modes, statistics |
| `activity_durations.png` | observed activity durations per discovered variant |

![learned graph](.figs/process_graph_model.png)
![lead time density](.figs/lead_time_density.png)

---

## Extending

* **New scenario:** build a `ProcessScenario` with your own `ProcessVariant`s
  (AND-precedence via `predecessors`, `GaussianDuration` per activity) and pass
  it to `DocumentGenerator`.
* **New estimator:** subclass `LeadTimeDensityEstimator` (implement `_fit` and
  `_pdf`) or `_WeightedVariantEstimator` (implement `_variant_samples`) and
  pass it to `LeadTimeAnalytics(model, estimators=[...])`.
* **Noisy real data:** use `--min-variant-share` to drop rare topologies
  (e.g. flows with missing documents).
