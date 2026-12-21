"""Interactive page to look into single runs round by round.

    python -m oas_experiments.explorer results/e1_frugal_sat12

A small server on this computer reads the results and serves one page
(``page.html``): regret over the run on top, and below one row per instance
with the solvers that ran, the closest others, the best solver and the regret.
Rounds are numbered like in the report (see ``results.scored_part``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import webbrowser
from collections.abc import Sequence
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from oas_experiments import io
from oas_experiments.analysis import metrics
from oas_experiments.results import (
    ResultError,
    run_directories,
    score_from,
    scored_part,
)

FILES = {
    "/": ("page.html", "text/html; charset=utf-8"),
    "/uPlot.js": ("uPlot.iife.min.js", "text/javascript"),
    "/uPlot.css": ("uPlot.min.css", "text/css"),
}
STREAM = ("stream", "stream_seed", "protocol")  # runs that share a stream


class Overview(NamedTuple):
    """What the views of *other* runs need from a run."""

    chosen: pd.Series  # share of rounds per chosen solver
    rolling: list[float | None]
    cumulative: list[float | None]


def _numbers(values: pd.Series) -> list[float | None]:
    """6 significant digits; NaN and infinity become ``None``."""
    return [float(f"{v:.6g}") if math.isfinite(v) else None for v in values]


class Explorer:
    """The runs of one experiment, loaded on demand."""

    def __init__(self, experiment_dir: str | Path) -> None:
        self.paths = {p.name: p for p in run_directories(experiment_dir)}
        self.runs = [self._describe(path) for path in self.paths.values()]
        self.overview = lru_cache(maxsize=None)(self._overview)
        self.run = lru_cache(maxsize=8)(self._run)

    @staticmethod
    def _describe(path: Path) -> dict[str, Any]:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        run = (meta.get("extra") or {}).get("run")
        if not isinstance(run, dict):
            raise ResultError(f"{path} was not produced by oas_experiments.run.")
        return {
            "id": path.name,
            "stream": run["stream"]["name"],
            "stream_seed": run["stream"]["seed"],
            "protocol": run["protocol"]["name"],
            "method": run["method"]["name"],
            "seed": run["seed"],
        }

    def _load(self, run_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Steps with the step metrics of the report, and the meta data."""
        result = io.load_result(self.paths[run_id])
        result = scored_part(result, score_from(result.meta))
        steps = result.steps.assign(run_id=run_id)
        run = pd.DataFrame({"run_id": [run_id], "maximize": [result.maximize]})
        steps = metrics.add_step_metrics(steps, run)
        return steps.assign(rolling=metrics.rolling(steps, "regret")), result.meta

    def _overview(self, run_id: str) -> Overview:
        steps, _ = self._load(run_id)
        return Overview(
            steps["primary"].value_counts(normalize=True),
            _numbers(steps["rolling"]),
            _numbers(steps["cum_regret"]),
        )

    def _same(self, run_id: str, keys: Sequence[str]) -> list[dict[str, Any]]:
        """The runs that agree with ``run_id`` in ``keys`` (itself included)."""
        this = next(r for r in self.runs if r["id"] == run_id)
        return [r for r in self.runs if all(r[k] == this[k] for k in keys)]

    def curves(self, run_id: str) -> list[dict[str, Any]]:
        """Regret curves of the other methods on the same stream and seed."""
        others = [
            (r["method"], self.overview(r["id"]))
            for r in self._same(run_id, (*STREAM, "seed"))
            if r["id"] != run_id
        ]
        return [
            {"method": m, "rolling": o.rolling, "cumulative": o.cumulative}
            for m, o in others
        ]

    def _run(self, run_id: str) -> dict[str, Any]:
        """Everything the page shows of one run; solvers are indices into
        ``algorithms``, and lists have one entry per round."""
        steps, meta = self._load(run_id)
        stream = meta["stream"]
        names = stream["algorithms"]
        index = {a: i for i, a in enumerate(names)}

        # Lanes: often the best or often chosen first, the same for all methods.
        group = self._same(run_id, STREAM)
        share = steps["vbs_algorithm"].value_counts(normalize=True)
        share = share.reindex(names, fill_value=0.0)
        for r in group:
            chosen = self.overview(r["id"]).chosen
            share += chosen.reindex(names, fill_value=0.0) / len(group)
        lanes = share.sort_values(ascending=False, kind="stable").index

        timeout = math.inf
        if stream["cutoff"] is not None:
            timeout = meta["par_factor"] * stream["cutoff"]
        unsolved = steps["vbs_cost"] >= timeout
        ran = [json.loads(r) for r in steps["runs"]]
        # A solver that ran and ties with the VBS counts as the best one.
        best = [
            next((a for a, r in runs.items() if r["runtime"] == cost), vbs)
            for runs, cost, vbs in zip(
                ran, steps["vbs_cost"], steps["vbs_algorithm"], strict=True
            )
        ]

        def saved(column: str) -> list | None:
            """A JSON column as lists over ``algorithms``; ``None`` if not saved."""
            if column not in steps or (steps[column] == "null").all():
                return None
            rows = [json.loads(v) for v in steps[column]]
            return [None if r is None else [r.get(a) for a in names] for r in rows]

        selector = meta["extra"]["run"]["method"]["selector"]["class"]
        return {
            "id": run_id,
            "algorithms": names,
            "lanes": [index[a] for a in lanes],
            "cutoff": stream["cutoff"],
            "drift": stream["drift_points"],
            "transitions": stream["transition_intervals"],
            "signals": meta["drift_steps"],
            "retrains": meta["retrain_steps"],
            "unit": "votes" if selector.endswith("PairwiseSelector") else "score",
            "instance_id": steps["instance_id"].tolist(),
            "primary": [index[a] for a in steps["primary"]],
            "best": [
                None if no else index[a] for a, no in zip(best, unsolved, strict=True)
            ],
            "runs": [
                [[index[a], None if r["censored"] else r["runtime"]] for a, r in x]
                for x in (runs.items() for runs in ran)
            ],
            "failed": ((steps["user_cost"] >= timeout) & ~unsolved).tolist(),
            "scores": saved("scores"),
            "rival": saved("rival_probs"),
            "uncertainty": _numbers(steps["pred_uncertainty"]),
            "regret": _numbers(steps["regret"]),
            "rolling": _numbers(steps["rolling"]),
            "cumulative": _numbers(steps["cum_regret"]),
        }


def make_server(explorer: Explorer, port: int) -> ThreadingHTTPServer:
    """The server, reachable from this computer only (``port`` 0: any free one)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            run_id = parse_qs(url.query).get("id", [""])[0]
            if url.path in FILES:
                name, kind = FILES[url.path]
                self._send(200, (Path(__file__).parent / name).read_bytes(), kind)
            elif url.path == "/api/runs":
                self._json(explorer.runs)
            elif url.path == "/api/run" and run_id in explorer.paths:
                self._json(explorer.run(run_id))
            elif url.path == "/api/curves" and run_id in explorer.paths:
                self._json(explorer.curves(run_id))
            else:
                self._send(404, b"not found", "text/plain")

        def _json(self, value: Any) -> None:
            body = json.dumps(value, separators=(",", ":"), allow_nan=False)
            self._send(200, body.encode(), "application/json")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            """No line per request."""

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m oas_experiments.explorer",
        description="Look into the runs of an experiment round by round.",
    )
    parser.add_argument("experiment_dir", help="results/<experiment>")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the page"
    )
    args = parser.parse_args(argv)
    try:
        server = make_server(Explorer(args.experiment_dir), args.port)
    except (ResultError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"{url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
