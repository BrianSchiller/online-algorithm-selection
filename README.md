# online-algorithm-selection

Experiments for the master thesis *Online Algorithm Selection for Instance
Streams under Data Drift*.

The methods (selectors, drift detectors, streams, the prequential evaluator)
live in [ASF](https://github.com/BrianSchiller/asf), package `asf.online`.
This repository holds everything specific to the thesis: experiment configs,
the runner, results, and later dataset preparation, analysis and plots. The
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
  datasets/                 placeholder: dataset preparation (SATCOMP)
  analysis/                 metrics.py, stats.py (see Metrics); plots.py, tables.py, style.py
  figures.py                python -m oas_experiments.figures (all figures and tables)
  report.py                 python -m oas_experiments.report  (LaTeX/PDF report of an experiment)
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

seeds: [0, 1, 2]               # selector seeds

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
  first column. Join with `runs` on `run_id`.

`collect_runs(dir)` and `collect_steps(dir, columns=[...])` return one of the
two. Incomplete run directories are skipped with a warning.

Metrics and statistics: see [Metrics](#metrics).

## Metrics

`oas_experiments.analysis.metrics` and `.stats` compute every number the
thesis reports from the frames of `load_experiment`. Defaults: `window=50`
steps, `tolerance=0.1`, `hold=2`, `cap=0.1`, `detection_tolerance=100`, `confidence=0.95`. All are
function parameters. Steps and drift points count from the first evaluated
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

**Per step** (`add_step_metrics`, within each run):

| metric | definition |
| --- | --- |
| `regret` | `user_cost - vbs_cost`; `vbs_cost - user_cost` when maximising |
| `cum_regret` | cumulative sum of `regret` |
| `vbs_hit` | 1.0 if the user gets the VBS result (`user_cost == vbs_cost`, so a tie with the VBS counts), else 0.0; its mean is `vbs_hit_rate`, Rook et al.'s selector accuracy |
| `extra_run` | 1.0 if more than one algorithm ran (`n_runs > 1`), else 0.0; its mean is `extra_run_rate` |
| `extra_cpu` | `compute_cost - primary_runtime` (CPU of extra runs; NaN when maximising) |
| `overhead_seconds` | `selector_seconds + detector_seconds` |
| `rolling(steps, column, window)` | trailing mean over `window` steps; NaN for the first `window - 1` steps |

**Per drift point** (`drift_metrics`). For a drift point `p`: `end` is the
next drift point or the end of the stream; `start` is `p`, or for gradual
drift the end of the transition interval that begins at `p`. Per step,
`r = user_cost - vbs_cost` (the regret) and `d = sbs_cost - vbs_cost` (the SBS
of the whole stream; both signs flipped when maximising). The closed gap of a
window `[a, b)` is `G(a, b) = 1 - sum(r[a:b]) / sum(d[a:b])`, NaN if
`sum(d[a:b]) <= 0` (the SBS is optimal on the whole window). Recovery works on
`G`, not on raw regret, so a harder segment where regret and gap grow together
does not count as degradation.

| metric | definition |
| --- | --- |
| `pre_gap` | `G(max(p - window, 0), p)` (shorter at the stream start; NaN at step 0 or when the gap sum is `<= 0`) |
| `low_gap` | smallest non-NaN `G(a, a + window)` over full windows with `p <= a` and `a + window <= end` (the trough) |
| `peak_regret` | largest mean regret of a full `window` inside `[p, end)` |
| `recovery` | `s - start` for the first `s >= start` such that the `hold` (default 2) consecutive, non-overlapping windows `[s + k * window, s + (k + 1) * window)`, `k = 0 .. hold - 1`, lie inside `[start, end)`, are not NaN and all have `G >= pre_gap - min(tolerance * max(pre_gap - low_gap, 0), cap)`: all but `tolerance` (default 10%) of the drop is gone, the closed gap is at most `cap` (default 0.1) below `pre_gap`, and it stays there. The closed gap has no lower bound, so without `cap` a deep drop would lower the bar far below the level before the drift; 0 = no visible degradation |
| not measurable | `pre_gap` is NaN, or `[start, end)` is shorter than `hold * window`: `recovery` is NaN and the drift point is not counted in `n_not_recovered` |
| not recovered | measurable, but no such `s`: `recovery` is NaN and the drift point counts in `n_not_recovered` |
| `extra_run_rate_before` / `_after` | share of steps with `n_runs > 1` in `[p - window, p)` / `[p, min(p + window, end))` |

Transition intervals that start inside the warm-start prefix have no drift
point in the evaluated stream and are ignored.

**Per run** (`run_table`): the config columns, `uses_detector` (the
selector's `detector` parameter is set), then `closed_gap`,
`vbs_hit_rate` (share of steps with the VBS result), `mean_user_cost` (from `OnlineResult.summary()`), `solver_cpu` (total
`compute_cost`), `extra_cpu`, `overhead_seconds` (totals), `extra_run_rate`
(share of steps with more than one run), `n_drift_signals`; `mean_delay`,
`n_missed`, `n_false_alarms` (ASF's `detection_metrics` with
`detection_tolerance`: a signal in `[p, p + tolerance]` detects `p`; NaN
without a detector, so a detector that never fires shows all drifts missed;
repeat signals inside a window are not false alarms), `n_false_alarms_strict`
(only the first signal in a window detects `p`, every other signal is a false
alarm);
`mean_recovery` (over the drift points that recovered), `n_not_recovered`
(measurable drift points that never recovered, see above),
`mean_peak_regret` (over all drift points); then the `param.*` columns. Drift
metrics are NaN for streams without drift points; CPU metrics are NaN when
maximising.

**Over seeds** (`aggregate`): grouped by `(stream, protocol, method)` (plus
`method_family` and `uses_detector`), pooling stream and selector seeds; per metric `<m>_mean`,
`<m>_std` (ddof 1) and `<m>_ci95` (half-width of the t-interval, NaN for
fewer than two values), and `n` runs. `aggregate_curves` gives
`[stream, protocol, method, method_family, uses_detector, step, mean, lo, hi]`
with
`lo`/`hi` = mean ∓ CI half-width per step; it refuses groups whose runs have
different drift points.

**Method comparison** (`stats`): a method's value in a (stream, protocol)
cell is its mean over seeds; only cells where every method has a value are
used, so filter the run table to the methods to compare first (offline
baselines exist only warm). `mean_ranks` (1 = best, ties averaged),
`friedman` (needs three or more methods), `wilcoxon_vs_reference`
(two-sided signed-rank test per method against a reference, Holm-corrected
`p_holm`; `median_diff` = method − reference). With 6 cells the smallest
exact Wilcoxon p-value is 0.031.

## Figures and tables

Needs matplotlib: `pip install -e ".[analysis]"` (included in `dev`).

```
python -m oas_experiments.figures results/pilot_sat12 --out figures/pilot_sat12
python -m oas_experiments.figures results/pilot_sat12 --out figures/pilot_sat12 --only front
```

Writes, for every stream and protocol in the results:

| file | content |
| --- | --- |
| `regret_<stream>_<protocol>.pdf` | rolling regret per method (mean, CI band), drift points dashed, transition intervals shaded |
| `extra_runs_<stream>_<protocol>.pdf` | rolling extra-run rate, same layout |
| `raster_<stream>_<protocol>.pdf` | detector signals per method and seed against the true drift (only if a method has a detector) |
| `front.pdf` | closed gap against solver CPU, one panel per stream and protocol, one line per method family (its sweep), ci95 error bars |
| `front_overhead.pdf` | the same with selector and detector time added to x |
| `table_main_<protocol>.tex` | closed gap, solver CPU, extra-run rate, recovery, drift points not recovered from: mean ± ci95 per method and stream; the best closed gap, recovery and not-recovered count in bold (CPU and extra runs are costs, not bolded) |
| `table_detection_<protocol>.tex` | delay, missed drifts, false alarms (window and strict) of methods with a drift detector |

`--only` takes the part before the stream name (`regret`, `extra_runs`,
`raster`, `front`, `front_overhead`, `table_main`, `table_detection`).
Tables are `tabular` environments (booktabs); `\input` them inside a `table`
with your own caption. Figures are 6.3 in wide (the thesis text width);
change it with `--width 4.5`, or `width=` when calling the functions in
`oas_experiments.analysis.plots` directly (call `style.apply()` first for the
thesis fonts). Colours are fixed per method family, assigned by sorted family
name, so they stay the same across the figures of one experiment.

## Report

A full LaTeX report of one experiment, compiled to PDF if `latexmk` is
installed:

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
(`Context`: runs, steps, the D2 frames, run table, aggregates per method,
segment and drift point, cumulative-regret curves).

Segments are the stretches between drift points (`metrics.segments`,
`metrics.segment_metrics`). They are named from the `schedule` of a `grouped`
drift block, dropping leading entries that the warm start used up, and `S1 ..
Sn` otherwise. The per-segment closed gap uses the SBS of the whole stream.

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
points at `online-selection` with all Phase 1 packages merged (`ae9fcb5`).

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
