"""LaTeX tables (booktabs) of the aggregate over seeds.

Each table function returns a ``tabular`` environment to ``\\input`` inside a
``table``. Cells read "mean ± ci95" in the column's format; the best mean per
quality column is bold (costs such as CPU and extra runs are traded against
quality, so they have no "best").
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from oas_experiments.analysis.style import method_order

Metrics = dict[str, tuple[str, bool | None, str]]

# metric -> (column header, whether higher is better (None = no bold), format);
# the formats are those of :func:`number`.
MAIN_METRICS = {
    "closed_gap": ("Closed gap", True, "f2"),
    "vbs_hit_rate": (r"VBS hit (\%)", True, "pct"),
    "mean_user_cost": ("Mean cost", False, "f0"),
    "solved_rate": (r"Solved (\%)", True, "pct"),
    "solver_cpu": ("CPU (h)", None, "hours"),
    "extra_run_rate": (r"Extra runs (\%)", None, "pct"),
}
# What a method spends besides the solver runs the user asked for.
COST_METRICS = {
    "mean_runs_per_instance": ("Runs/instance", None, "f2"),
    "extra_cpu": ("Extra CPU (h)", None, "hours"),
    "overhead_seconds": ("Overhead (s)", None, "f0"),
    "n_retrains": ("Retrains", None, "count"),
    "n_drift_signals": ("Drift signals", None, "count"),
}
# Quality data (maximize): the user's result is a fitness, and there is no
# cutoff or runtime, hence nothing solved and no CPU time.
QUALITY = {"mean_user_cost": ("Mean fitness", True, "f3")}
RUNTIME_ONLY = {"solved_rate", "solver_cpu", "extra_cpu"}
DETECTION_METRICS = {
    "mean_delay": ("Delay", False, "f1"),
    "n_missed": ("Missed", False, "count"),
    "n_false_alarms": ("False alarms", False, "count"),
    "n_false_alarms_strict": ("False alarms (strict)", False, "count"),
}


def number(value: float, fmt: str) -> str:
    """A number as text: ``f0``-``f3`` fixed decimals, ``count`` an integer
    (one decimal if a mean over seeds is not whole), ``pct`` a share in
    percent, ``hours`` seconds in whole hours. NaN is ``--``."""
    if pd.isna(value):
        return "--"
    if fmt == "pct":
        return f"{100 * value:.0f}"
    if fmt == "hours":  # one decimal below 10 h
        hours = value / 3600
        return "0" if hours == 0 else f"{hours:.1f}" if hours < 10 else f"{hours:.0f}"
    if fmt == "count":
        return f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"
    return f"{value:.{int(fmt[1:])}f}"


def main_table(agg: pd.DataFrame, protocol: str, maximize: bool = False) -> str:
    """Closed gap, VBS hit rate, mean cost, share of solved instances, solver
    CPU and extra-run rate, per method and stream.

    Parameters
    ----------
    agg
        Aggregate over seeds (``<metric>_mean``, ``<metric>_ci95`` per stream,
        protocol and method).
    protocol
        The protocol to tabulate.
    maximize
        Quality data: mean fitness instead of mean cost, no solved or CPU columns.
    """
    return _metric_table(agg[agg["protocol"] == protocol], _for(MAIN_METRICS, maximize))


def cost_table(agg: pd.DataFrame, protocol: str, maximize: bool = False) -> str:
    """:data:`COST_METRICS` per method and stream; parameters as in
    :func:`main_table`. ``agg`` must aggregate these metrics."""
    return _metric_table(agg[agg["protocol"] == protocol], _for(COST_METRICS, maximize))


def _for(metrics: Metrics, maximize: bool) -> Metrics:
    """``metrics`` as they apply to quality data if ``maximize``."""
    if not maximize:
        return metrics
    return {k: QUALITY.get(k, v) for k, v in metrics.items() if k not in RUNTIME_ONLY}


def pivot_table(
    agg: pd.DataFrame,
    column: str,
    metric: str,
    *,
    headers: dict | None = None,
    higher: bool | None = None,
    fmt: str = "f2",
) -> str:
    """One metric per method (rows) and value of ``column`` (columns).

    Parameters
    ----------
    agg
        Aggregate of one stream and protocol with ``method``, ``method_family``,
        ``column`` and ``<metric>_mean`` / ``<metric>_ci95``.
    column
        Column whose values become table columns, e.g. ``segment``.
    metric
        The metric in the cells ("mean ± ci95").
    headers
        LaTeX header per value of ``column`` (default: the escaped value).
    higher
        Whether higher is better; the best mean per column is bold. None: no bold.
    fmt
        Number format, see :func:`number`.
    """
    keys = sorted(agg[column].unique())
    headers = headers or {}
    return _method_table(
        method_order(agg),
        [headers.get(k, escape(k)) for k in keys],
        [(agg[agg[column] == k], metric, higher, fmt) for k in keys],
    )


def detection_table(agg: pd.DataFrame, protocol: str) -> str:
    """Detection delay, missed drifts and false alarms of the methods with a
    drift detector (``uses_detector``); empty if there are none."""
    data = agg[(agg["protocol"] == protocol) & agg["uses_detector"]]
    return "" if data.empty else _metric_table(data, DETECTION_METRICS)


def _metric_table(data: pd.DataFrame, metrics: Metrics) -> str:
    """``metrics`` per method, in one group of columns per stream; with one
    stream its name is left out."""
    streams, k = sorted(data["stream"].unique()), len(metrics)
    groups = [
        _row([""] + [rf"\multicolumn{{{k}}}{{c}}{{{escape(s)}}}" for s in streams]),
        " ".join(
            rf"\cmidrule(lr){{{2 + i * k}-{1 + (i + 1) * k}}}"
            for i in range(len(streams))
        ),
    ]
    return _method_table(
        method_order(data),
        [label for _ in streams for label, *_ in metrics.values()],
        [
            (data[data["stream"] == stream], metric, higher, fmt)
            for stream in streams
            for metric, (_, higher, fmt) in metrics.items()
        ],
        groups if len(streams) > 1 else [],
    )


def _method_table(
    methods: list[str],
    header: list[str],
    columns: list[tuple[pd.DataFrame, str, bool | None, str]],
    above: Sequence[str] = (),
) -> str:
    """One row per method; a column is ``(rows, metric, higher, format)``."""
    cells = [_column(methods, *column) for column in columns]
    rows = [[escape(m), *row] for m, *row in zip(methods, *cells, strict=True)]
    return tabular(["Method", *header], rows, "l" + "r" * len(columns), above)


def _column(
    methods: list[str], rows: pd.DataFrame, metric: str, higher: bool | None, fmt: str
) -> list[str]:
    """The cells of one metric; ``--`` for methods or metrics not in ``rows``."""
    names = [f"{metric}_mean", f"{metric}_ci95"]
    values = rows.set_index("method").reindex(index=methods, columns=names)
    mean = values[names[0]]
    best = None if higher is None else mean.max() if higher else mean.min()
    return [_cell(m, ci, fmt, bold=m == best) for m, ci in values.to_numpy()]


def tabular(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    spec: str,
    above: Sequence[str] = (),
    sep: str = "\n",
) -> str:
    """A booktabs ``tabular`` of LaTeX cells, with the lines ``above`` the header
    and ``sep`` between rows."""
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *above, _row(header)]
    lines += [r"\midrule", sep.join(map(_row, rows)), r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _row(cells: Sequence[str]) -> str:
    return " & ".join(cells) + r" \\"


def _cell(mean: float, ci: float, fmt: str, bold: bool) -> str:
    if pd.isna(mean):
        return "--"
    text = number(mean, fmt)
    if not pd.isna(ci):
        text += rf" $\pm$ {number(ci, fmt)}"
    return rf"\textbf{{{text}}}" if bold else text


_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "→": r"$\to$",
}


def escape(text: object) -> str:
    """Any text as LaTeX (special characters escaped)."""
    return "".join(_SPECIAL.get(c, c) for c in str(text))
