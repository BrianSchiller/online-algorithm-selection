"""The explorer's data (checked on the fixture results) and its server."""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request

import pandas as pd
import pytest

from conftest import FIXTURE_RESULTS
from oas_experiments.analysis import metrics
from oas_experiments.explorer import Explorer, main, make_server
from oas_experiments.results import load_experiment

EXPERIMENT = FIXTURE_RESULTS / "fixture_exp"
RUN = "sudden-s0__cold__rook__seed0"
STATIC = "sudden-s0__warm10__static__seed0"
PER_ROUND = [
    "instance_id",
    "primary",
    "best",
    "runs",
    "failed",
    "uncertainty",
    "regret",
    "rolling",
    "cumulative",
]


@pytest.fixture(scope="module")
def explorer():
    return Explorer(EXPERIMENT)


@pytest.fixture
def copy(tmp_path):
    return shutil.copytree(EXPERIMENT, tmp_path / "exp")


def _edit_steps(run_dir, edit):
    steps = pd.read_parquet(run_dir / "steps.parquet")
    edit(steps).to_parquet(run_dir / "steps.parquet", index=False)


def test_payload_matches_the_saved_steps(explorer):
    run = explorer.run(RUN)
    steps = pd.read_parquet(EXPERIMENT / RUN / "steps.parquet")
    names = run["algorithms"]
    assert all(len(run[key]) == 40 for key in [*PER_ROUND, "scores"])
    assert [names[i] for i in run["primary"]] == steps["primary"].tolist()
    assert sorted(run["lanes"]) == [0, 1, 2]
    assert (run["cutoff"], run["drift"], run["unit"]) == (100.0, [25], "votes")
    assert run["rival"] is None
    for row, runs, scores, best, failed in zip(
        steps.itertuples(),
        run["runs"],
        run["scores"],
        run["best"],
        run["failed"],
        strict=True,
    ):
        saved = json.loads(row.runs)
        assert [names[i] for i, _ in runs] == list(saved)
        assert [t is None for _, t in runs] == [r["censored"] for r in saved.values()]
        assert dict(zip(names, scores, strict=True)) == json.loads(row.scores)
        assert best is None or names[best] == row.vbs_algorithm
        assert (best is None) == (row.vbs_cost >= 1000)
        assert failed == (row.user_cost >= 1000 > row.vbs_cost)
    json.dumps(run, allow_nan=False)


def test_curves_match_the_report(explorer):
    results = load_experiment(EXPERIMENT)
    steps = metrics.add_step_metrics(results.steps, results.runs)
    curve = metrics.rolling_curves(steps, "regret")
    expected = curve[curve["run_id"] == RUN]["value"]
    got = pd.Series(explorer.run(RUN)["rolling"], index=expected.index, dtype=float)
    pd.testing.assert_series_equal(got, expected, check_names=False, rtol=1e-5)
    # same stream, protocol and seed only
    (other,) = explorer.curves(RUN)
    assert other["method"] == "ds-ts"
    other_run = explorer.run("sudden-s0__cold__ds-ts__seed0")
    assert other["cumulative"] == other_run["cumulative"]


def test_lanes_are_the_same_for_all_methods_of_a_stream(explorer):
    lanes = {
        tuple(explorer.run(r["id"])["lanes"])
        for r in explorer.runs
        if r["protocol"] == "cold"
    }
    assert len(lanes) == 1


def test_runs_without_scores(explorer, copy):
    assert explorer.run(STATIC)["scores"] is None  # saved as null
    _edit_steps(copy / RUN, lambda s: s.drop(columns=["scores", "rival_probs"]))
    assert Explorer(copy).run(RUN)["scores"] is None  # result of an older ASF


def test_score_from_numbers_the_rounds_like_the_report(explorer, copy):
    path = copy / RUN / "meta.json"
    meta = json.loads(path.read_text())
    meta["extra"]["run"]["protocol"]["score_from"] = 10
    path.write_text(json.dumps(meta))
    run, full = Explorer(copy).run(RUN), explorer.run(RUN)
    assert run["drift"] == [15]
    assert run["runs"] == full["runs"][10:]
    assert run["scores"] == full["scores"][10:]


def test_a_tie_with_the_best_solver_counts_as_best(copy):
    def tie(steps):
        """The primary run is as good as the VBS, which is another solver."""
        first = steps.iloc[0]
        other = next(a for a in ("a0", "a1", "a2") if a != first["primary"])
        steps.loc[0, "vbs_algorithm"] = other
        steps.loc[0, "vbs_cost"] = json.loads(first["runs"])[first["primary"]][
            "runtime"
        ]
        return steps

    _edit_steps(copy / RUN, tie)
    run = Explorer(copy).run(RUN)
    assert run["best"][0] == run["primary"][0]


def test_quality_data_has_no_unsolved_rounds(copy):
    path = copy / RUN / "meta.json"
    meta = json.loads(path.read_text())
    meta["maximize"], meta["stream"]["cutoff"] = True, None
    path.write_text(json.dumps(meta))
    run = Explorer(copy).run(RUN)
    assert run["cutoff"] is None
    assert None not in run["best"] and not any(run["failed"])


def test_server(explorer):
    server = make_server(explorer, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path):
        url = f"http://127.0.0.1:{server.server_port}{path}"
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.read()

    try:
        assert b"Round explorer" in get("/")
        assert len(get("/uPlot.js")) > 10_000 and get("/uPlot.css")
        assert len(json.loads(get("/api/runs"))) == 10
        assert json.loads(get(f"/api/run?id={RUN}"))["id"] == RUN
        assert len(json.loads(get(f"/api/curves?id={RUN}"))) == 1
        for bad in ("/api/run?id=nope", "/api/run?id=../fixture_exp", "/x.py"):
            with pytest.raises(urllib.error.HTTPError, match="404"):
                get(bad)
    finally:
        server.shutdown()
        server.server_close()


def test_main_reports_a_bad_directory(tmp_path, capsys):
    assert main([str(tmp_path), "--no-browser"]) == 2
    assert "no results" in capsys.readouterr().err
