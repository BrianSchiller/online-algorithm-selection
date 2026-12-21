# online-algorithm-selection

Experiments for the master thesis *Online Algorithm Selection for Instance
Streams under Data Drift*.

The methods (selectors, drift detectors, streams, the prequential evaluator)
live in [ASF](https://github.com/BrianSchiller/asf), package `asf.online`.
This repository holds everything specific to the thesis: experiment configs,
the runner, results, analysis and the report. The
seam between the two is a saved `OnlineResult`: ASF writes and reads result
files, this repository never does so itself.

## Layout

```
configs/                    experiment configs (YAML)
src/oas_experiments/
  config.py                 YAML -> grid of single runs, run ids
  build.py                  config blocks -> selector objects
  streams.py                stream kinds -> asf InstanceStream
  provenance.py             commit + dirty flag of this repo and ASF, --final checks
  io.py                     result paths; the only caller of OnlineResult.save/load
  run.py                    python -m oas_experiments.run    (one run)
  list.py                   python -m oas_experiments.list   (run ids of a config)
  launch.py                 python -m oas_experiments.launch (all missing runs, in parallel)
  results.py                load an experiment into DataFrames
  analysis/                 metrics.py, stats.py (see Metrics); plots.py, tables.py, style.py
  report.py                 python -m oas_experiments.report  (LaTeX/PDF report of an experiment)
  explorer/                 python -m oas_experiments.explorer (single runs, round by round)
scripts/                    SLURM job array (submit.sh, slurm_array.sh)
tests/                      tests, schema-v1 fixture results
results/                    <experiment>/<run id>/{meta.json, steps.parquet}  (not versioned)
```

## Install

Python 3.10 or newer. For development, with the ASF clone next to this
repository (`../asf`):

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"           # installs ASF at the pinned commit
pip install -e "../asf[online,aslib]"   # then replaces it with your local clone
```

The order matters: `pip install -e .` installs the pinned ASF and can replace
your local clone, so repeat the last line after it. Every result records which ASF commit was
imported and whether the checkout was dirty.

For final runs, skip the last line; see [Final runs](#final-runs).

## Workflow

1. **Describe the experiment** in one YAML file under `configs/`
   (format below).
2. **List its runs**:
   ```
   python -m oas_experiments.list configs/example_toy_sudden.yaml
   ```
3. **Run them**, one process per run. A single run:
   ```
   python -m oas_experiments.run configs/example_toy_sudden.yaml --run-id sudden-s0__cold__ds-ts__seed0
   ```
   or every run without a result, several at a time (on a laptop or
   workstation; see [On a cluster](#on-a-cluster) for SLURM):
   ```
   python -m oas_experiments.launch configs/example_toy_sudden.yaml --jobs 8
   python -m oas_experiments.launch configs/example_toy_sudden.yaml --jobs 8 --match "*__cold__*"
   ```
   The result goes to `results/<experiment>/<run id>/`. Use `--results-dir`
   or the environment variable `OAS_RESULTS_DIR` for another location.
   `launch` writes the output of each run to
   `results/_logs/<experiment>/<run id>.log`, limits numerical libraries to
   one thread per run, lists failed runs at the end and only starts runs
   without a result, so after a failure you simply launch again.
   `--dry-run` prints what would start.
4. **Load the results**:
   ```python
   from oas_experiments.results import load_experiment

   results = load_experiment("results/example_toy_sudden")
   results.runs  # one row per run
   results.steps  # one row per run and step
   ```

### Re-running

- A run whose result exists is skipped (exit code 0).
- If the existing result was produced with a different config for the same
  run id (you changed a parameter but kept the method name), the run fails
  with exit code 3 instead of silently keeping the old result. Rename the
  method, or pass `--overwrite`.
- A result directory appears only when it is complete: ASF saves into a
  temporary sibling directory (`<run id>.tmp-<pid>`), which is then renamed.
  Leftover `.tmp-` directories of killed jobs are ignored and can be deleted.

### On a cluster

Runs are independent, so an experiment is a SLURM job array: task `N` runs
the N-th line (0-based) of `oas_experiments.list` via `run --index N`.

```
bash scripts/submit.sh configs/my_experiment.yaml            # pilot
bash scripts/submit.sh configs/my_experiment.yaml --final    # thesis results
```

`submit.sh` activates `$OAS_VENV` (default `.venv`), counts the runs and
submits `scripts/slurm_array.sh` as an array with at most `MAX_PARALLEL`
(default 100) tasks at once; arguments after the config go to `run`. Adjust
the `#SBATCH` lines (time, memory, account) in `slurm_array.sh` to the
cluster. Task output goes to `logs/`.

To redo failed tasks, submit again: tasks whose result exists finish
immediately. `python -m oas_experiments.list <config> --missing` shows what
is still missing. The index always counts over all runs of the config, so it
stays valid while results arrive.

## Config format

A config is a grid: streams × stream seeds × protocols × methods × selector
seeds. See `configs/example_toy_sudden.yaml` for a complete file.

```yaml
name: my_experiment            # results/<name>/

evaluation:                    # optional; these are the defaults
  par_factor: 10.0
  result_mode: best_of_scheduled   # or: primary

seeds: [0, 1, 2]               # selector seeds; `seeds: stream` = the stream seed (one run per stream)

protocols:
  - {name: warm200, type: warm, n_warmstart: 200}
  - {name: cold, type: cold}

streams:
  - name: sudden
    kind: aslib                # see "Stream kinds"
    seeds: [0]                 # stream seeds (default [0])
    params: {...}              # passed to the stream kind

methods:
  - name: ds-ts
    protocols: [warm200]       # optional: restrict to some protocols
    selector:
      class: asf.online.selectors.DiscountedTSSelector
      params: {gamma: 0.99}
```

**Run ids** have the form
`<stream>-s<stream seed>__<protocol>__<method>__seed<selector seed>`.
They are built from names only, so adding methods, streams or seeds never
changes the ids of existing runs. Names consist of letters and digits with
single `.`, `_` or `-` in between.

**Protocols.** `warm` fits the selector on the first `n_warmstart` instances
of the stream (all algorithms observed) and evaluates on the rest; `cold`
evaluates on the whole stream. Step numbers and drift points in a result
count from the first evaluated instance, so the same stream has its drift at
a different step under each protocol. Offline baselines only make sense warm:
give them `protocols: [<warm protocol>]`.

A cold protocol can set `score_from: n` (`{name: cold, type: cold,
score_from: 500}`): the selector runs on the whole stream as usual, but
`load_experiment` scores only the instances from `n` on, like the reference
period of Rook et al. The first `n` steps are dropped when loading, the rest
is renumbered from 0 (drift points, drift signals and retrains shift with
it), and `OnlineResult.summary()` is recomputed on the scored part. Only
`sbs_cost` stays the SBS of the whole stream (the steps hold only the runs
made, so it cannot be chosen again) and `retrain_seconds` stays the total.

**Selector blocks.** Inside `params`, three forms are built into objects:

| YAML | becomes |
| --- | --- |
| `{class: pkg.mod.Name, params: {...}}` | an instance, `Name(**params)`, built recursively |
| `{type: pkg.mod.Name}` | the class itself (for arguments like `model_class`) |
| `{type: pkg.mod.Name, params: {...}}` | the class with preset arguments, `functools.partial(Name, **params)`, e.g. a `model_class` with `n_estimators: 50` |
| `"${seed}"`, `"${stream.cutoff}"` | the run's selector seed, the stream's cutoff |

The top-level selector always receives `random_state=<selector seed>`; do not
set it yourself. Nested components that need a seed take `"${seed}"`.

**Hyperparameters** are plain config values. To compare settings, either list
them as separately named methods (`ds-ts-g95`, `ds-ts-g99`; YAML anchors and
`<<:` merge keys avoid repetition) or give the method a `sweep`:

```yaml
  - name: frugal-unc
    sweep:
      gate.params.rate: [0.1, 0.25, 0.5]   # dotted path inside selector.params
    selector:
      class: asf.online.selectors.FrugalPairwiseSelector
      params:
        gate:
          class: asf.online.gate.UncertaintyGate
          params: {rate: 0.25, random_state: "${seed}"}   # the value is replaced
```

This expands into the methods `frugal-unc-rate0.1`, `frugal-unc-rate0.25` and
`frugal-unc-rate0.5` (name, last part of the path, value). Several paths give
every combination (`-rate0.1-n2`, ...). The enclosing block of a path must be
in the selector; the last key may be new. Swept runs store `family` and
`sweep` in `meta.extra.run.method`, and `load_experiment` reports the family
as `method_family` (the method name for runs without a sweep), so the points
of a cost-versus-quality curve can be grouped.

### Stream kinds

| kind | builds | seed goes to |
| --- | --- | --- |
| `aslib` | one or more ASlib scenarios (`root`, `scenarios`), ordered by the `drift` block; without one, in random order | sampling and shuffling |
| `bin_packing` | a folder of `.bpp` files (`root`), performance = Falkenauer fitness (maximised, cutoff inf); `drift` as for `aslib` | sampling and shuffling |

For `aslib` the `drift` block chooses how the
instances are ordered (see `configs/example_sat12_switching.yaml` and ASF's
`docs/features/stream_construction.md`):

```yaml
- name: sat12-halves
  kind: aslib
  params:
    root: ../../aslib_data          # relative to the working directory
    scenarios: [SAT12-HAND, SAT12-INDU, SAT12-RAND]   # stacked; must share features, solvers, cutoff
  drift:
    builder: grouped                # play groups one after another
    params:
      labels: scenario              # or best_algorithm | {clusters: n} | {feature: <expr>, quantiles: n}
      schedule: [SAT12-HAND, SAT12-INDU, SAT12-RAND, SAT12-HAND, SAT12-INDU, SAT12-RAND]
      # segment_length: 300         # default: all instances, each group split evenly over its entries
      # transition_length: 100      # default 0 = sudden; a list entry [A, B] mixes groups
```

`builder: sorted` orders by `key: {feature: <column or expression>}` (e.g.
`nclauses / nvars`) or `key: {runtime: [algorithms] | all, agg: max}`, with
optional `ascending` and `jitter`. Clusters are always computed with seed 0,
so a cluster id means the same cluster for every stream seed.

`bin_packing` can also replay fixed streams instead of building them:
`params: {root: ..., order: <csv>}` (no `drift` block). The CSV has the columns
`seed, instance_id, segment` in stream order; the stream seed picks the rows,
drift points are where `segment` changes, and instances may repeat (a repeat
gets the id `<id>~1`, `<id>~2`, ...).
`configs/rook_orders/` holds Rook et al.'s exact 150 streams, exported from
their result cache with `scripts/export_rook_orders.py`.

`bin_packing` reads Rook et al.'s instances (`BppInstances/E_120_N_40_60` is
the set their code uses). Its performance is a quality, so every method on it
needs `maximize: true` (building the selector fails otherwise), and grouped
`labels` default to `best_algorithm`, the fittest heuristic. Rook's three
streams are in `configs/rook_bpp.yaml`.

## What a result contains

ASF defines the files (OnlineResult schema v1: `meta.json` and
`steps.parquet`). The runner adds the following under `meta.extra`:

| key | content |
| --- | --- |
| `experiment` | experiment name, run id, config file name, hash of the parsed config |
| `run` | the resolved config of this run: method with selector block, stream, protocol, seed, evaluation settings. `${seed}` is substituted; `${stream.cutoff}` stays symbolic (its value is `meta.stream.cutoff`) |
| `repo` | commit, dirty flag and source of this repository |
| `asf_pinned_commit` | the ASF commit pinned in `pyproject.toml` |
| `final` | whether the run was started with `--final` |
| `environment` | Python version, platform, versions of numpy, pandas, scikit-learn, scipy, pyarrow |

The state of ASF itself is recorded by ASF as `meta.asf`.

### Loading

`load_experiment(dir)` reads every run with `OnlineResult.load`, rejects any
`schema_version` it does not know, and returns:

- `runs`: one row per run. Config columns (`method`, `selector_class`,
  `stream`, `stream_seed`, `protocol`, `protocol_type`, `n_warmstart`, `seed`,
  ...), everything `OnlineResult.summary()` reports (`closed_gap`,
  `mean_user_cost`, `mean_compute_cost`, ...), totals over the stream
  (`total_compute_cost`, `total_user_cost`, `total_selector_seconds`,
  `total_detector_seconds`), provenance (`final`, `repo_commit`, `asf_commit`,
  `config_hash`, `environment`, ...), the stream description (`n_instances`,
  `n_features`, `n_algorithms`, `sbs_algorithm_stream`,
  `sbs_algorithm_warmstart`, `stream_params`, `stream_drift`), the resolved
  `selector_config`, and the selector parameters as `param.*` columns
  (`param.gamma`, `param.detector.chunk_size`).
- `steps`: the per-step frames of all runs stacked, with `run_id` as the
  first column. Join with `runs` on `run_id`. The large columns `scores` and
  `rival_probs` are left out; the [explorer](#explorer) reads them per run.

Incomplete run directories are skipped with a warning.

Metrics and statistics: see [Metrics](#metrics).

## Metrics

`oas_experiments.analysis.metrics` and `.stats` compute every number the
thesis reports from the frames of `load_experiment`. The defaults (window,
tolerances, confidence) are the constants at the top of `metrics.py`. Steps and drift points count from the first evaluated
instance, so never compare curves across protocols or streams.

```python
from oas_experiments.analysis import metrics, stats

table = metrics.run_table(results.runs, results.steps)  # one row per run
summary = metrics.aggregate(table)  # over seeds
steps = metrics.add_step_metrics(results.steps, results.runs)
curves = metrics.aggregate_curves(metrics.rolling_curves(steps, "regret"), results.runs)
```

`load_experiment` also gives per run `maximize` and, as lists in step
indexing, `drift_points`, `transition_intervals` (half-open `[start, end)`),
`drift_steps` and `retrain_steps`.

The docstrings define every metric exactly:

| function | gives |
| --- | --- |
| `metrics.add_step_metrics`, `rolling` | per step: regret, VBS hit, extra runs, overhead; rolling means |
| `metrics.drift_metrics` | per drift point: level before, trough, recovery, peak regret, extra-run rates |
| `metrics.segment_metrics` | per segment between drift points: closed gap, VBS hit rate |
| `metrics.run_table` | per run: config, totals, detection and drift metrics, `param.*` |
| `metrics.aggregate`, `aggregate_curves` | over stream and selector seeds: mean, std, 95% t-interval |
| `stats.mean_ranks`, `friedman`, `wilcoxon_vs_reference` | method comparison over (stream, protocol) cells; filter to methods that every cell has first |

## Report

A full LaTeX report of one experiment, compiled to PDF if `latexmk` is
installed. Needs matplotlib: `pip install -e ".[analysis]"` (included in `dev`).

```
python -m oas_experiments.report results/test_sat12 --out reports/test_sat12
python -m oas_experiments.report results/test_sat12 --out reports/x --sections summary,stream,results
python -m oas_experiments.report results/test_sat12 --out reports/x --no-pdf
python -m oas_experiments.report results/test_sat12 --out reports/test_sat12 --per-protocol
```

`--per-protocol` writes one report per protocol to `<out>/<protocol>/`
(`report.restrict(ctx, protocol)`); each method family keeps its colour across
them (`style.pin_families`). Methods are listed in the order of the
experiment's config file (`configs/<config_file>`, `style.pin_order`), else by
name.

It writes `report.tex`, one `sections/<name>.tex` per section (each can be
`\input` into the thesis on its own), `figures/*.pdf` and `report.pdf`.
Sections, in order:

| section | content |
| --- | --- |
| `summary` | the experiment in a few lines (a box if runs are not final or dirty, a note if there are too few cells for tests), the main table (closed gap, VBS hit rate, mean cost, share of solved instances, CPU, extra-run rate) and the cost-quality front |
| `stream` | per stream: construction (kind, params, drift builder, schedule, instances, SBS) and, per protocol, drift points, a segment table (most frequent VBS, VBS/SBS cost, unsolved share), oracle costs over time, oracle-best algorithm per segment |
| `methods` | method, family (with sweeps), protocols (if several), the selector settings set in the config |
| `results` | per protocol a cost table (runs per instance, CPU of extra runs, overhead, retrains, drift signals); per stream and protocol cumulative regret, solver runs per instance, primary choice per method against the VBS |
| `drift` | detection tables; per stream and protocol with drift: rolling regret as one panel per method (drift signals as ticks), extra-run rate of the methods with extra runs, closed gap and VBS hit rate per segment, and per drift point recovery, peak regret and change of the extra-run rate |
| `statistics` | mean ranks, Friedman, Wilcoxon against `online-pairwise` (else the best-ranked method) over the (stream, protocol) cells every method has; empty below three cells or methods |
| `appendix` | metric definitions, provenance (code, environment, run dates) and every run |

Figures lose their matplotlib titles in the report (captions say what they
show), except panel grids over several streams or protocols.

A section is a function `(ctx, out) -> str` that returns LaTeX and saves its
figures with `out.figure(fig, name, caption)`. To change the report for
another scenario, pass other section names to `report.write_report`, or add a
function to `report.SECTIONS`. All frames come from `report.load(dir)`
(`Context`: runs, steps, run table, aggregates per method, segment and drift
point, curves over time).

Segments are the stretches between drift points (`metrics.segments`,
`metrics.segment_metrics`). They are named from the `schedule` of a `grouped`
drift block, dropping leading entries that the warm start used up, and `S1 ..
Sn` otherwise. The per-segment closed gap uses the SBS of the whole stream.

## Explorer

An interactive page to look into single runs, round by round:

```
python -m oas_experiments.explorer results/test_sat12
```

It opens `http://127.0.0.1:8765/` (`--port`, `--no-browser`; stop with
Ctrl+C) and reads the results directly, so restart it to see new runs. On top
is the regret of the run, with the other methods of the same stream in grey;
drag to zoom, click to jump. Below is one row per instance:

| mark | meaning |
| --- | --- |
| filled block | chosen solver |
| outlined block | extra run |
| thin grey bar | did not run; longer = closer to being chosen (the closest five) |
| dot | best solver (a solver that ran, if several are equally good) |
| cross | ran, but timed out |
| bar on the right | regret, from 0 to cutoff - 1; hatched red if the instance was solvable but not solved, hatched grey if no solver finishes |

The bar icon under a drift point in the chart opens the regret per round before
and after that drift: the closest 50 instances on each side (or another number),
without those that no solver finishes. Scroll (wheel or scroll bar) to move
through the whole run; drift signals are marked in violet, and the arrows next to
"drift signals" go from one to the next. Click a bar to jump to its round. The
panel stays open when you switch the method.

Closeness is scaled within each round (1 = highest score, 0 = median or
lower) and is not a probability; the tooltip shows the saved scores. Solvers
are ordered by how often they are best or chosen, over all methods of the
stream. Keys `n` / `p` jump to the next / previous round of the kind chosen
under "Jump to", and the address keeps run and round, so it works as a link.

Grey bars need the columns `scores` and `rival_probs`, which ASF saves since
`b94df72`; older results show everything else. Rounds are numbered as in the
report (`score_from` included), but a curve is one run, not a mean over seeds.

The chart uses [uPlot](https://github.com/leeoniya/uPlot) 1.6.32 (MIT), whose
files are in the package.

## Final runs

Results that go into the thesis must be traceable to committed code:

```
pip install -e .        # this repo from a clean clone, ASF at the pinned commit
python -m oas_experiments.run <config> --run-id <id> --final
```

`--final` refuses to start (exit code 4) unless

- this repository is a git checkout without uncommitted or untracked files,
- the imported ASF has a known commit and no uncommitted changes, and
- that commit is the one pinned in `pyproject.toml`.

To move the pin, push the ASF commit, change the hash in the
`asf[online,aslib] @ git+...@<hash>` line of `pyproject.toml` and commit. The pin
points at `online-selection` (`b94df72`: saves the scores of all solvers).

## Tests

```
pytest
ruff check . && ruff format --check .
```

- `tests/fixtures/results/` holds small result directories that follow schema
  v1. Their numbers are synthetic (so tests can rely on fixed values) and are
  written with ASF's `OnlineResult.save` by
  `python tests/fixtures/make_fixtures.py`.
- `tests/test_e2e.py` runs all 15 runs of the example config with the
  installed ASF and loads them back.
