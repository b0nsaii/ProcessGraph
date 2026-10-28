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

**Disturbance (rework):** in B the utility connection sometimes fails its
acceptance test and has to be redone – once, twice or (rarely) three times.
Each repetition is an extra document of the same activity. The analysis finds
these additional variants without being told about them, and quantifies what
they cost in lead time (see [Rework analysis](#rework-disturbances)).

---

## Quick start

```bash
uv sync                                   # install deps + the graphflow package (.src layout)
uv run graphflow all                      # template figure + ~5000 documents + analysis + figures
uv run graphflow all --no-rework          # same without the rework disturbance (pure A/B data)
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
topologies as noise), `--no-rework` (template/generate/all: disable the
disturbance). `python -m graphflow …` works too.

---

## Project layout

```
.src/graphflow/
├── core/            domain-neutral, shared by both sides
│   ├── graph.py       ProcessGraph – weighted DAG, unit-flow weights, linear combination (+, *);
│   │                  occurrence keys for repeated activities (occurrence_key, base_activity, occurrence)
│   └── plotting.py    DagPlotter, DecompositionPlot (multi-row "overall = w·G1 + w·G2 + …" figures)
├── generation/      ground truth – ONLY used to create data
│   ├── scenario.py    GaussianDuration, Repetition, Activity, ProcessVariant, ProcessScenario, default_scenario()
│   ├── generator.py   DocumentGenerator (simulates projects), DocumentWriter (JSON + manifest)
│   └── template.py    TemplateFigure (clean, annotated rendition of the sketch)
├── analysis/        learns from JSON only – never imports `generation`
│   ├── documents.py   ActivityDocument, DocumentRepository (load + validate *.json)
│   ├── flows.py       Flow (one project instance), FlowExtractor (link-based grouping)
│   └── model.py       ProcessGraphModel, DiscoveredVariant (overall graph + decomposition + rework families)
├── analytics/       time-to-delivery density on top of the learned model
│   ├── estimators.py  LeadTimeDensityEstimator (ABC) + EmpiricalKDE / VariantMixture / MonteCarloGraph
│   ├── report.py      LeadTimeAnalytics facade, AnalyticsResult, LeadTimeStatistics
│   ├── rework.py      ReworkAnalyzer, ReworkReport (lead-time cost of repeated activities)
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
are the edges of the graph. Rework documents carry the same `activity`, depend
on the previous attempt and add `"remarks": "Rework after failed acceptance
test"` (free text – the analysis does not use it).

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
| Utility connection rework (each repeat) | – | 10 ± 2 |
| P(0 / 1 / 2 / 3 reworks) | – | 70 % / 20 % / 7 % / 3 % |
| Nominal lead time with 1 / 2 / 3 reworks | – | ≈ 72 / 83 / 94 |

Durations are `N(mean, σ)` truncated at a minimum (`GaussianDuration`). The
activities that differ between A and B (integrated foundation vs. separate
foundation + utility connections) have different time spans, so the path a
project takes decides its delivery time.

### Scheduling

`DocumentGenerator` repeatedly samples a variant with probability = its weight
and simulates one project: the project starts at a random date within three
years; each activity starts when **all** predecessors are finished plus a
hand-off lag and ends after a sampled duration. Whole projects are generated
until the target document count is reached (5000 → ~1100 projects, 4 documents
per A-project, 5–8 per B-project).

**Rework model.** A `Repetition(probabilities, duration)` attached to an
activity of a `ProcessVariant` draws the number of extra attempts `k` per
project. `ProcessVariant.graph(repeats)` unrolls the loop into the chain
`utility_connections → utility_connections#2 → … → utility_connections#(k+1)`;
successors (the frame) wait for the *last* attempt. Rework lies on B's critical
path, so each repeat adds ≈ 11 days (10 days of work plus 1 day of hand-off).
`ProcessScenario.expanded_variants()` lists the resulting ground-truth
topologies (`B`, `B+1×utility_connections`, …) with their probabilities. They
are recorded in the manifest (`expected_variant_weights`) for validation only.

---

## Workflow 2 – graph modelling (`analysis`)

1. **Load** – `DocumentRepository` reads and validates every `*.json`
   (missing fields, `end < start` are reported in `model.issues`, not fatal).
2. **Flows** – `FlowExtractor` groups documents into flows = weakly connected
   components of the `depends_on` link graph (union-find; `project_id` is not
   used). Dangling links are reported.
3. **Per-flow graph** – each `Flow` maps documents to an activity-type graph and
   computes its **unit-flow** weights. If an activity occurs several times in
   one flow, the occurrences are ordered by start time and keyed
   `activity`, `activity#2`, `activity#3`, … (occurrence keys). That keeps
   repetitions as distinct nodes, so the graph stays acyclic and every flow is
   still one unit of flow.
4. **Overall graph** – mean of all per-flow unit-flow graphs.
5. **Decomposition** – flows with identical topology form a
   `DiscoveredVariant`; its weight is its share of flows. Labels A, B, … are
   assigned by descending weight. By construction
   `overall == Σ weight_k · graph_k` (reconstruction error ≈ 1e-14).
6. **Families (rework detection)** – each variant is collapsed by folding
   `a#k` back onto `a` and dropping the resulting self-edges. Variants with the
   same collapsed topology form a family, and the member with the fewest
   repetitions is the family *base*. `model.describe("C")` → `"B + 1×
   utility_connections rework"`; `model.extra_repetitions(label)` gives the
   repeat counts; `model.no_rework_weights()` moves each family's mass onto
   its base (the "no rework" what-if). This needs no prior knowledge: rework
   is recognised purely because one flow contains the same activity type more
   than once.

### Edge-weight semantics: unit flow

Every project pushes one unit of "flow" from start to end; a fork splits it
evenly, a join adds it up. That reproduces the sketch exactly: graph I has
1.0 everywhere, graph II has 0.5 / 0.5 on both parallel branches, every cut
sums to 1, and mixtures are plain linear combinations. With A = 0.6, B = 0.4
the overall graph is 0.8 / 0.2 on **both** stages. With rework, the 0.2 that
enters the utility branch leaves it spread over `utility_connections#k →
structural_frame` (≈ 0.15 + 0.03 + 0.02 + 0.005). Mass is still conserved.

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

The base class also provides `cdf`, `mean` and `quantile` (computed from the
pdf on the grid).

### Rework disturbances

If the model contains rework, `LeadTimeAnalytics.default_estimators(model)`
adds a `MonteCarloGraphEstimator(weights=model.no_rework_weights(),
name="What-if: no rework")`. `ReworkAnalyzer` then builds a `ReworkReport`:

* for each family, the members with their repeat count, number of flows,
  weight, median lead time and Δ median against the base;
* the share of flows that are affected;
* mean / P50 / P90 for the observed mix versus the no-rework what-if (both
  computed with Monte Carlo on the learned graphs, so they are comparable).

The report is part of `AnalyticsResult.report()` and is drawn in
`.figs/rework_impact.png`.
Typical output (seed 42, with rework):

```
Decomposition: overall = 0.597·A + 0.292·B + 0.068·C + 0.032·D + 0.011·E
  Variant C: 74 flows, weight 0.068  [B + 1× utility_connections rework]
  ...
Families (variants identical up to repeated activities):
  A: A (0.597)  total 0.597
  B: B (0.292), C (0.068), D (0.032), E (0.011)  total 0.403
Lead time (days)           n     mean    std    P10    P50    P90
  all flows              1095    54.5   11.1   44.2   50.0   69.0
  variant A               654    47.0    2.9   43.4   47.0   50.9
  variant B               320    61.0    3.7   56.1   61.2   65.7
  variant C                74    72.7    4.7   67.0   72.7   78.2
  variant D                35    82.4    5.0   77.1   82.0   89.2
  variant E                12    95.4    4.3   90.5   95.2  100.6
Density modes:
  Empirical KDE (all flows)          47.0 d, 61.2 d
  Monte Carlo graph simulation       47.3 d, 61.4 d
Rework: 11.1% of all flows repeat at least one activity
  Family B:  label  repeats    n  weight  median  Δmedian vs B
                 B        0   320   0.292    61.2     +0.0   B (base path)
                 C        1    74   0.068    72.7    +11.5   B + 1× utility_connections rework
                 D        2    35   0.032    82.0    +20.8   B + 2× utility_connections rework
                 E        3    12   0.011    95.2    +34.0   B + 3× utility_connections rework
  Lead time impact (Monte Carlo on learned graphs):
                                   mean    P50    P90
    actual (with rework)           54.5   50.0   69.1
    What-if: no rework             52.6   50.0   63.4
    rework costs +1.8 d on average, +5.6 d at P90
```

The two main modes (A ≈ 47 d, B ≈ 61 d) remain. Rework adds a long right tail
of small bumps at about +11, +21 and +34 days. Each bump is too light to count
as a separate mode in the overall density, but it is clearly separated as a
discovered variant. The average cost is small (+1.8 d), but the risk
(P90 +5.6 d) and the affected B projects (+11 to +34 d) are hit hard.

### Figures (`.figs/`)

| File | Content |
|---|---|
| `template.png` | annotated rendition of the sketch (ground-truth scenario) |
| `process_graph_model.png` | graph learned from the documents: overall = Σ w · variant (incl. rework variants `#2`, `#3`, …), with observed durations per node |
| `lead_time_density.png` | histogram, the density estimates, variant components, modes, statistics, what-ifs |
| `activity_durations.png` | observed activity durations per discovered variant (rework attempts as separate columns) |
| `rework_impact.png` | lead time per variant with Δ median vs. family base, plus the observed mix vs. the "no rework" density (with a log-scale inset of the tail); only written when rework is detected |

![learned graph](.figs/process_graph_model.png)
![lead time density](.figs/lead_time_density.png)
![rework impact](.figs/rework_impact.png)

---

## Extending

* **New scenario:** build a `ProcessScenario` with your own `ProcessVariant`s
  (AND-precedence via `predecessors`, `GaussianDuration` per activity,
  optional `repetitions={activity: Repetition(...)}` for rework) and pass it
  to `DocumentGenerator`.
* **New estimator:** subclass `LeadTimeDensityEstimator` (implement `_fit` and
  `_pdf`) or `_WeightedVariantEstimator` (implement `_variant_samples`) and
  pass it to `LeadTimeAnalytics(model, estimators=[...])`.
* **Noisy real data:** use `--min-variant-share` to drop rare topologies
  (e.g. flows with missing documents).
