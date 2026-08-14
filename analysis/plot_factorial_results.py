"""Build the portfolio figure from finalized aggregate factorial outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BLACK = "#111111"
COBALT = "#2457E6"
MID_GRAY = "#686868"
LIGHT_GRAY = "#D9D9D9"
WHITE = "#FFFFFF"

CITY_COLORS = {"NYC": BLACK, "Seattle": COBALT}
CITY_MARKERS = {"NYC": "o", "Seattle": "s"}

EFFECT_ORDER = [
    "pl_pref",
    "pref_x_lockers",
    "n_lockers",
    "three_way",
    "pref_x_capacity",
    "lockers_x_capacity",
    "van_capacity",
]

EFFECT_LABELS = {
    "pl_pref": "Locker preference",
    "pref_x_lockers": "Preference × locker count",
    "n_lockers": "Locker count",
    "three_way": "Three-way interaction",
    "pref_x_capacity": "Preference × capacity–fleet",
    "lockers_x_capacity": "Locker count × capacity–fleet",
    "van_capacity": "Capacity–fleet configuration",
}

CONTEXT_ORDER = [
    ("NYC", "11221"),
    ("NYC", "11218"),
    ("NYC", "10001"),
    ("Seattle", "98115"),
    ("Seattle", "98122"),
    ("Seattle", "98104"),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require_columns(rows: list[dict[str, str]], columns: set[str], name: str) -> None:
    if not rows:
        raise ValueError(f"{name} contains no rows")
    missing = columns.difference(rows[0])
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(sorted(missing))}")


def load_factor_values(path: Path) -> dict[tuple[str, str], float]:
    rows = read_csv(path)
    require_columns(rows, {"city", "effect", "median_variance_share_pct"}, path.name)
    values = {
        (row["city"], row["effect"]): float(row["median_variance_share_pct"])
        for row in rows
    }
    expected = {(city, effect) for city in CITY_COLORS for effect in EFFECT_ORDER}
    missing = expected.difference(values)
    if missing:
        raise ValueError(f"Factor table is missing required rows: {sorted(missing)}")
    return values


def load_nox_values(path: Path) -> list[dict[str, float | str]]:
    rows = read_csv(path)
    require_columns(
        rows,
        {
            "city",
            "zip",
            "context",
            "effect",
            "factor_contrast",
            "mean_system_nox_change_pct",
            "system_nox_change_pct_ci95_low",
            "system_nox_change_pct_ci95_high",
            "system_nox_q_exact_signflip",
        },
        path.name,
    )
    preference_rows = {
        (row["city"], row["zip"]): row for row in rows if row["effect"] == "pl_pref"
    }
    expected = set(CONTEXT_ORDER)
    if expected.difference(preference_rows):
        raise ValueError(
            f"NOx table is missing required rows: {sorted(expected.difference(preference_rows))}"
        )

    output: list[dict[str, float | str]] = []
    for key in CONTEXT_ORDER:
        row = preference_rows[key]
        if row["factor_contrast"] != "100% − 5.5% preference":
            raise ValueError(f"Unexpected preference contrast for {key}: {row['factor_contrast']}")
        # The source expresses reductions as negative percentage changes. Plot
        # positive magnitudes so farther right consistently means more reduction.
        reduction = -float(row["mean_system_nox_change_pct"])
        ci_low = -float(row["system_nox_change_pct_ci95_high"])
        ci_high = -float(row["system_nox_change_pct_ci95_low"])
        output.append(
            {
                "city": row["city"],
                "zip": row["zip"],
                "context": row["context"],
                "reduction": reduction,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "q": float(row["system_nox_q_exact_signflip"]),
            }
        )
    return output


def load_qc_summary(path: Path) -> tuple[int, int]:
    rows = read_csv(path)
    require_columns(
        rows,
        {
            "city",
            "completed_simulation_rows",
            "completed_scenario_cells",
            "all_cells_complete",
        },
        path.name,
    )
    if {row["city"] for row in rows} != set(CITY_COLORS):
        raise ValueError("QC table does not contain one summary row for each city")
    if any(row["all_cells_complete"] != "True" for row in rows):
        failed = [row["city"] for row in rows if row["all_cells_complete"] != "True"]
        raise ValueError(f"QC table contains incomplete city panels: {failed}")

    total_simulations = sum(int(row["completed_simulation_rows"]) for row in rows)
    seed_counts: set[int] = set()
    for row in rows:
        simulations = int(row["completed_simulation_rows"])
        cells = int(row["completed_scenario_cells"])
        if cells <= 0 or simulations % cells:
            raise ValueError(
                f"Cannot derive a balanced seed count for {row['city']}: "
                f"{simulations} simulation rows across {cells} scenario cells"
            )
        seed_counts.add(simulations // cells)
    if len(seed_counts) != 1:
        raise ValueError(f"Cities use different seed counts: {sorted(seed_counts)}")
    return total_simulations, seed_counts.pop()


def style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(BLACK)
    axis.spines["bottom"].set_color(BLACK)
    axis.tick_params(colors=BLACK, labelsize=10.5, length=0)
    axis.grid(axis="x", color=LIGHT_GRAY, linewidth=0.8)
    axis.set_axisbelow(True)


def add_panel_heading(axis: plt.Axes, title: str, subtitle: str) -> None:
    axis.text(
        0,
        1.10,
        title,
        transform=axis.transAxes,
        color=BLACK,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    axis.text(
        0,
        1.045,
        subtitle,
        transform=axis.transAxes,
        color=MID_GRAY,
        fontsize=10.5,
        ha="left",
        va="bottom",
    )


def plot_factor_importance(axis: plt.Axes, values: dict[tuple[str, str], float]) -> None:
    y = np.arange(len(EFFECT_ORDER), dtype=float)
    height = 0.32
    offsets = {"NYC": -height / 1.8, "Seattle": height / 1.8}

    for city in CITY_COLORS:
        city_values = [values[(city, effect)] for effect in EFFECT_ORDER]
        bars = axis.barh(
            y + offsets[city],
            city_values,
            height=height,
            color=CITY_COLORS[city],
            edgecolor="none",
            label=city,
            zorder=3,
        )
        for bar, value in zip(bars, city_values, strict=True):
            axis.text(
                value + 0.9,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                color=BLACK,
                fontsize=9.4,
                ha="left",
                va="center",
            )

    axis.set_yticks(y, [EFFECT_LABELS[effect] for effect in EFFECT_ORDER])
    axis.invert_yaxis()
    axis.set_xlim(0, 80)
    axis.set_xticks([0, 20, 40, 60, 80])
    axis.set_xlabel("Median share of design variance (%)", color=BLACK, fontsize=11, labelpad=10)
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.19),
        frameon=False,
        fontsize=10.5,
        handlelength=1.3,
        ncol=2,
        borderaxespad=0,
        columnspacing=1.5,
    )
    add_panel_heading(
        axis,
        "A. Factor importance for demographic burden",
        "Median across 48 ZIP × demographic-group outcomes per city",
    )
    style_axis(axis)


def plot_nox_contrasts(
    axis: plt.Axes, rows: list[dict[str, float | str]], seed_count: int
) -> None:
    y = np.array([0, 1, 2, 3.65, 4.65, 5.65])
    labels = [f"{row['city']}  ·  {row['zip']}  ·  {row['context']}" for row in rows]

    for position, row in zip(y, rows, strict=True):
        city = str(row["city"])
        reduction = float(row["reduction"])
        left_error = reduction - float(row["ci_low"])
        right_error = float(row["ci_high"]) - reduction
        axis.errorbar(
            reduction,
            position,
            xerr=np.array([[left_error], [right_error]]),
            fmt=CITY_MARKERS[city],
            markersize=7.2,
            markerfacecolor=CITY_COLORS[city],
            markeredgecolor=CITY_COLORS[city],
            ecolor=CITY_COLORS[city],
            elinewidth=1.8,
            capsize=4,
            capthick=1.8,
            zorder=4,
        )
        axis.text(
            float(row["ci_high"]) + 0.18,
            position,
            f"{reduction:.1f}%",
            color=BLACK,
            fontsize=9.5,
            ha="left",
            va="center",
        )

    axis.axhline(2.82, color=LIGHT_GRAY, linewidth=1)
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlim(76.5, 86.6)
    axis.set_xticks([78, 80, 82, 84, 86])
    axis.set_xlabel("Reduction in total system NOx (%)", color=BLACK, fontsize=11, labelpad=10)
    axis.text(
        1,
        -0.19,
        "Whiskers: 95% CI  ·  exact sign-flip q = .002 for all contrasts",
        transform=axis.transAxes,
        color=MID_GRAY,
        fontsize=9.4,
        ha="right",
        va="top",
    )
    add_panel_heading(
        axis,
        "B. Full-adoption NOx contrast",
        f"100% vs 5.5% parcel-locker preference; {seed_count} matched seeds",
    )
    style_axis(axis)


def build_figure(
    factor_path: Path, nox_path: Path, qc_path: Path, output_path: Path
) -> None:
    factor_values = load_factor_values(factor_path)
    nox_rows = load_nox_values(nox_path)
    total_simulations, seed_count = load_qc_summary(qc_path)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.facecolor": WHITE,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "text.color": BLACK,
            "axes.labelcolor": BLACK,
        }
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(14.4, 8.8),
        gridspec_kw={"width_ratios": [1.12, 0.88], "wspace": 0.34},
    )
    plot_factor_importance(axes[0], factor_values)
    plot_nox_contrasts(axes[1], nox_rows, seed_count)

    figure.suptitle(
        "Parcel-locker preference drives modeled burden differences—and reduces system NOx",
        x=0.06,
        y=0.975,
        ha="left",
        color=BLACK,
        fontsize=20,
        fontweight="bold",
    )
    figure.text(
        0.06,
        0.925,
        f"{total_simulations:,} full-factorial agent-based simulations across "
        "three NYC and three Seattle ZIP-code contexts",
        ha="left",
        va="top",
        color=MID_GRAY,
        fontsize=11.5,
    )

    figure.add_artist(
        plt.Line2D(
            [0.06, 0.94],
            [0.132, 0.132],
            transform=figure.transFigure,
            color=LIGHT_GRAY,
            lw=1,
        )
    )
    figure.text(
        0.06,
        0.104,
        "Factor importance is the median share of factorial design variance. "
        "NOx points are matched-seed preference contrasts",
        ha="left",
        va="top",
        color=MID_GRAY,
        fontsize=9.4,
    )
    figure.text(
        0.06,
        0.076,
        "averaged across locker-count and capacity–fleet settings. Demographic burden "
        "summaries come from the private AERMOD research workflow.",
        ha="left",
        va="top",
        color=MID_GRAY,
        fontsize=9.4,
    )
    figure.text(
        0.06,
        0.048,
        "Proprietary AERMOD inputs and concentration surfaces are excluded from this "
        "repository; results are simulated, not measured exposure.",
        ha="left",
        va="top",
        color=MID_GRAY,
        fontsize=9.4,
    )
    figure.text(
        0.94,
        0.014,
        "Aggregate finalized results",
        ha="right",
        va="bottom",
        color=MID_GRAY,
        fontsize=8.8,
    )

    figure.subplots_adjust(left=0.22, right=0.94, top=0.78, bottom=0.29)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=240, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor-data", type=Path, required=True)
    parser.add_argument("--nox-data", type=Path, required=True)
    parser.add_argument("--qc-data", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "figures" / "factorial_results.png",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    build_figure(
        arguments.factor_data,
        arguments.nox_data,
        arguments.qc_data,
        arguments.output,
    )
