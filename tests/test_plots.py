from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.container import ErrorbarContainer  # noqa: E402

from analysis_frames import agg_frame, curves_frame, runs_frame  # noqa: E402
from oas_experiments.analysis import plots, style  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _vlines(ax):
    return [line for line in ax.lines if line.get_label().startswith("_")]


def _fronts(ax):
    return {c.get_label(): c for c in ax.containers if isinstance(c, ErrorbarContainer)}


def test_family_styles_are_sorted_and_stable():
    styles = style.family_styles(["b", "a", "b"])
    assert list(styles) == ["a", "b"]
    assert styles["a"]["color"] == style.PALETTE[0]
    assert styles == style.family_styles(["a", "b"])


def test_family_styles_beyond_palette_change_line_and_fill():
    styles = style.family_styles([f"f{i:02d}" for i in range(9)])
    assert styles["f08"]["color"] == styles["f00"]["color"]
    assert (styles["f08"]["dash"], styles["f08"]["fill"]) == (1, "none")


def test_method_curves_draw_methods_drift_and_transitions():
    fig, ax = plots.method_curves(
        curves_frame(), runs_frame(), "switch", "warm", "Rolling regret"
    )
    labels = [
        line.get_label() for line in ax.lines if not line.get_label().startswith("_")
    ]
    assert sorted(labels) == ["ds-ts", "rook", "single", "unc-rate0.1", "unc-rate0.5"]
    assert len(_vlines(ax)) == 2  # drift points
    assert len(ax.patches) == 1  # transition interval
    assert ax.get_ylabel() == "Rolling regret"
    assert ax.get_legend() is not None


def test_method_curves_family_shares_colour_and_varies_style():
    _, ax = plots.method_curves(
        curves_frame(), runs_frame(), "switch", "warm", "Rolling regret"
    )
    lines = {line.get_label(): line for line in ax.lines}
    a, b = lines["unc-rate0.1"], lines["unc-rate0.5"]
    assert a.get_color() == b.get_color()
    assert a.get_linestyle() != b.get_linestyle()


def _band_ys(ax):
    """y values of all CI bands (single-seed methods have none)."""
    return np.concatenate(
        [p.vertices[:, 1] for c in ax.collections for p in c.get_paths()]
    )


def test_bands_are_clipped_to_the_possible_range():
    curves = curves_frame()  # the first method has mean 0 and lo = -0.05
    _, ax = plots.method_curves(
        curves, runs_frame(), "switch", "warm", "Rolling regret"
    )
    lowest = _band_ys(ax).min()
    assert lowest == 0
    curves["hi"] += 1  # above a rate of 1
    _, ax = plots.method_curves(
        curves, runs_frame(), "switch", "warm", "Extra-run rate", bounds=(0, 1)
    )
    highest = _band_ys(ax).max()
    assert highest == 1


def test_curves_without_drift_and_method_filter():
    _, ax = plots.method_curves(
        curves_frame(), runs_frame(), "calm", "cold", "Extra-run rate", methods=["rook"]
    )
    assert [line.get_label() for line in ax.lines] == ["rook"]
    assert not ax.patches
    assert ax.get_ylabel() == "Extra-run rate"


def test_front_one_line_per_family_and_single_markers():
    _, ax = plots.cost_quality_front(agg_frame(), "switch", "warm")
    fronts = _fronts(ax)
    assert sorted(fronts) == ["ds-ts", "rook", "single", "unc"]
    unc = fronts["unc"].lines[0]
    assert len(unc.get_xdata()) == 2 and unc.get_linestyle() == "-"
    assert list(unc.get_xdata()) == sorted(unc.get_xdata())
    assert fronts["rook"].lines[0].get_linestyle() == "None"
    assert unc.get_marker() == style.PROTOCOL_MARKERS["warm"]
    assert ax.get_xlabel() == "Solver CPU (h)"
    assert ax.get_ylabel() == "Closed gap (wall-clock time)"


def test_front_error_bars_skip_missing_ci():
    agg = agg_frame()
    _, ax = plots.cost_quality_front(agg, "switch", "cold")
    single = _fronts(ax)["single"]  # one seed: ci95 is NaN -> zero-length bars
    for bars in single.lines[2]:
        assert np.allclose(np.ptp(np.concatenate(bars.get_segments()), axis=0), 0)
    rook = _fronts(ax)["rook"]
    assert len(rook.lines[2]) == 2  # x and y error bars


def test_front_drops_nan_cpu_with_warning():
    agg = agg_frame()
    agg.loc[agg.method == "ds-ts", "solver_cpu_mean"] = np.nan
    with pytest.warns(UserWarning, match="ds-ts"):
        _, ax = plots.cost_quality_front(agg, "switch", "warm")
    assert "ds-ts" not in _fronts(ax)


def test_front_without_any_cpu_says_so():
    agg = agg_frame()
    agg["solver_cpu_mean"] = np.nan
    with pytest.warns(UserWarning):
        _, ax = plots.cost_quality_front(agg, "calm", "cold")
    assert not _fronts(ax)
    assert [t.get_text() for t in ax.texts] == ["no CPU data"]


def test_front_grid_has_one_panel_per_stream_and_protocol():
    fig, axes = plots.front_grid(agg_frame())
    assert axes.shape == (2, 2)  # protocols x streams
    assert [ax.get_title() for ax in axes.flat] == [
        "calm, cold",
        "switch, cold",
        "calm, warm",
        "switch, warm",
    ]
    assert all(ax.get_legend() is None for ax in axes.flat)
    assert len(fig.legends) == 1


def test_front_grid_hides_missing_panels():
    agg = agg_frame()
    agg = agg[~((agg.stream == "calm") & (agg.protocol == "warm"))]
    _, axes = plots.front_grid(agg)
    assert [ax.get_visible() for ax in axes.flat] == [True, True, False, True]


def test_small_multiples_one_panel_per_method_with_signals():
    runs = runs_frame()
    curves = curves_frame()
    methods = sorted(curves[curves.stream == "switch"]["method"].unique())
    fig, axes = plots.small_multiples(curves, runs, "switch", "warm", "Regret")
    shown = [ax for ax in axes.flat if ax.get_visible()]
    assert [ax.texts[0].get_text() for ax in shown] == style.method_order(
        curves[curves.stream == "switch"]
    )
    assert len(shown) == len(methods)
    detector = runs[(runs.stream == "switch") & runs.uses_detector]["method"]
    for ax in shown:
        ticks = [line for line in ax.lines if line.get_marker() == "|"]
        assert bool(ticks) == (ax.texts[0].get_text() in set(detector))


def test_front_by_solver_runs():
    agg = agg_frame().assign(
        mean_runs_per_instance_mean=2.0, mean_runs_per_instance_ci95=0.0
    )
    _, ax = plots.cost_quality_front(agg, "switch", "warm", by_runs=True)
    assert ax.get_xlabel() == "Solver runs per instance"
    assert set(_fronts(ax)["rook"].lines[0].get_xdata()) == {2.0}
