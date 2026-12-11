"""Plot controlled score-perturbation diagnostics from a seed-mean CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import numpy as np

from common.plot_style import require_times_new_roman
from common.tables import save_table_pdf


REQUIRED_COLUMNS = (
    "noise_sigma",
    "empirical_plugin_error_delta_raw",
    "theorem2_lhs_gap_raw",
    "theorem2_rhs_raw",
    "loss_minus_half_U_star_raw",
    "corollary1_correction_rhs_raw",
)

# Native PDF page and axes boxes (points) for the paper's vector figures.
# A fixed page box keeps the printed font size independent of tick labels.
PAGE_AND_AXES = {
    "linear_error": (453, 254, 82.6602, 57.0039, 367.38, 194.04),
    "nonlinear_error": (437, 244, 84.1, 58.4438, 343.98, 181.44),
    "reward_gap": (555, 342, 99.1, 67.5063, 452.16, 270.0),
    "loss": (559, 353, 103.1, 67.5063, 452.16, 270.0),
}
PLUGIN_ERROR_FONT_SIZE = 20
THEOREM2_FONT_SIZE = 25
COROLLARY1_FONT_SIZE = 25


def paper_axes(kind: str):
    width, height, left, bottom, axes_width, axes_height = PAGE_AND_AXES[kind]
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([left / width, bottom / height, axes_width / width, axes_height / height])
    return fig, ax


def load_mean_csv(path: Path, columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Read required numeric columns and sort them by noise level."""

    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"The CSV has no data rows: {path}")
    missing = [column for column in columns if column not in rows[0]]
    if missing:
        raise KeyError("Missing required CSV columns: " + ", ".join(missing))

    data = {
        column: np.asarray([float(row[column]) for row in rows], dtype=float)
        for column in columns
    }
    order = np.argsort(data["noise_sigma"])
    return {column: values[order] for column, values in data.items()}


def configure_style() -> None:
    """Use the serif and math fonts of the paper diagnostics."""

    require_times_new_roman()
    plt.style.use("default")
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "savefig.bbox": None,
        }
    )


def positive_xy(
    noise: np.ndarray,
    values: np.ndarray,
    label: str,
    minimum: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite values above ``minimum`` for a logarithmic y-axis."""

    mask = np.isfinite(noise) & np.isfinite(values) & (values > minimum)
    if not np.any(mask):
        raise ValueError(f"{label} has no finite positive value for a log-y plot.")
    omitted = int(np.size(mask) - np.count_nonzero(mask))
    if omitted:
        print(f"Log-y omitted {omitted} nonpositive/non-finite {label} point(s).")
    return noise[mask], values[mask]


def finalize_axes(ax: plt.Axes, xlabel: str, ylabel: str, fontsize: float) -> None:
    """Apply the reference axes, grid, tick, and spine styling."""

    ax.set_xscale("symlog", linthresh=1e-3, linscale=1.0, base=10)
    ax.set_yscale("log")
    ax.set_xticks([0.0, 0.001, 0.01, 0.1, 0.5])
    ax.set_xticklabels(["0", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "0.5"])
    ax.tick_params(
        axis="y", which="minor", left=False, right=False, labelsize=fontsize * 0.87
    )
    ax.set_xlabel(xlabel, fontsize=fontsize, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=fontsize, labelpad=10)
    ax.tick_params(
        axis="both", which="major", labelsize=fontsize * 0.87, width=0.9, length=7
    )
    ax.grid(axis="both", color="0.97", alpha=1.0, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#000000")
        spine.set_linewidth(0.9)


def add_legend(ax: plt.Axes, fontsize: float) -> None:
    legend = ax.legend(loc="upper left", ncol=1, frameon=True, fontsize=fontsize * 0.87)
    legend.get_frame().set_alpha(1.0)
    legend.get_frame().set_edgecolor("0.82")
    legend.get_frame().set_linewidth(0.75)


def set_comparison_scale(ax: plt.Axes, limits: tuple[float, float]) -> None:
    """Keep every finite measured gap visible, including zero and negative values."""
    values = np.concatenate([line.get_ydata() for line in ax.get_lines()])
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValueError("No finite comparison values.")
    if np.all(values > 0):
        ax.set_ylim(min(limits[0], values.min() / 1.1), max(limits[1], values.max() * 1.1))
        return

    nonzero = np.abs(values[values != 0])
    threshold = max(nonzero.min(), nonzero.max() * 1e-4) if nonzero.size else 1e-5
    ax.set_yscale("symlog", linthresh=threshold)
    ax.relim()
    ax.autoscale(axis="y")
    ax.axhline(0, color="0.75", linewidth=0.6, zorder=0)


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        format="pdf",
        dpi=300,
        facecolor="#FFFFFF",
    )
    plt.close(fig)
    print(f"Saved: {path}")


def plot_plugin_error(data: dict[str, np.ndarray], path: Path, experiment: str) -> Path:
    # At sigma=0 the theoretical error is zero.  Values below 1e-15 are only
    # floating-point residue and are omitted from the logarithmic y-axis.
    noise, delta = positive_xy(
        data["noise_sigma"],
        data["empirical_plugin_error_delta_raw"],
        r"empirical $\widehat{\Delta}_T$",
        minimum=1e-15,
    )
    fig, ax = paper_axes(f"{experiment}_error")
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(
        noise,
        delta,
        color="tab:orange",
        marker="s",
        markeredgecolor="tab:orange",
        linestyle="--",
        linewidth=1.7,
        markersize=8.0,
        label=r"Empirical plug-in error",
    )
    finalize_axes(
        ax,
        r"Noise scale $\sigma$",
        r"$\widehat{\Delta}_T$",
        PLUGIN_ERROR_FONT_SIZE,
    )
    if experiment == "linear":
        ax.set_xscale("log")
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        # Positive noise values span 0.001 through 0.5, with 5% log margins.
        margin = (noise.max() / noise.min()) ** 0.05
        ax.set_xlim(noise.min() / margin, noise.max() * margin)
    else:
        ax.set_xscale("symlog", linthresh=1e-3, linscale=0.12, base=10)
        ax.set_xlim(0, 0.58)
    ax.set_xticks([0.001, 0.01, 0.1, 0.5])
    ax.set_xticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "0.5"])
    add_legend(ax, PLUGIN_ERROR_FONT_SIZE)
    save_figure(fig, path)
    return path


def plot_theorem2(data: dict[str, np.ndarray], path: Path, experiment: str) -> Path:
    raw_noise = data["noise_sigma"]
    gap = data["theorem2_lhs_gap_raw"]
    rhs_noise, rhs = positive_xy(
        raw_noise, data["theorem2_rhs_raw"], "Theorem 2 RHS"
    )
    fig, ax = paper_axes("reward_gap")
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(
        raw_noise,
        gap,
        color="tab:blue",
        marker="o",
        markeredgecolor="tab:blue",
        linewidth=1.7,
        markersize=10.0,
        label="Priced trajectory-conditioned gap",
    )
    ax.plot(
        rhs_noise,
        rhs,
        color="tab:orange",
        marker="s",
        markeredgecolor="tab:orange",
        linestyle="--",
        linewidth=1.7,
        markersize=10.0,
        label=r"$B/V + 2\widehat{\Delta}_T$",
    )
    finalize_axes(
        ax,
        r"Noise scale $\sigma$",
        r"$\widehat{d}_T$",
        THEOREM2_FONT_SIZE,
    )
    set_comparison_scale(ax, (1e-5, 20.0 if experiment == "linear" else 1.0))
    add_legend(ax, THEOREM2_FONT_SIZE)
    save_figure(fig, path)
    return path


def plot_corollary1(data: dict[str, np.ndarray], path: Path) -> Path:
    raw_noise = data["noise_sigma"]
    lhs = data["loss_minus_half_U_star_raw"]
    rhs_noise, rhs = positive_xy(
        raw_noise,
        data["corollary1_correction_rhs_raw"],
        "Corollary 1 rearranged RHS",
    )
    fig, ax = paper_axes("loss")
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.plot(
        raw_noise,
        lhs,
        color="tab:blue",
        marker="o",
        markeredgecolor="tab:blue",
        linewidth=1.7,
        markersize=10.0,
        label=r"Prediction loss $-\frac{1}{2}U^\star$",
    )
    ax.plot(
        rhs_noise,
        rhs,
        color="tab:orange",
        marker="s",
        markeredgecolor="tab:orange",
        linestyle="--",
        linewidth=1.7,
        markersize=10.0,
        label=r"$\frac{1}{2}(B/V+2\widehat{\Delta}_T)$",
    )
    finalize_axes(
        ax,
        r"Noise scale $\sigma$",
        r"Prediction loss $-\frac{1}{2}U^\star$",
        COROLLARY1_FONT_SIZE,
    )
    set_comparison_scale(ax, (1e-5, 0.1))
    # Leave the full exponent glyph inside the original paper's tight PDF crop.
    for value, label in zip(ax.get_yticks(), ax.get_yticklabels()):
        if np.isclose(value, ax.get_ylim()[1], rtol=1e-8, atol=0):
            clearance = ScaledTranslation(0, -0.75 / 72, fig.dpi_scale_trans)
            label.set_transform(label.get_transform() + clearance)
    add_legend(ax, COROLLARY1_FONT_SIZE)
    save_figure(fig, path)
    return path


def plot_csv(csv_path: Path, output: Path, experiment: str) -> None:
    configure_style()
    if experiment == "linear":
        columns = (
            *REQUIRED_COLUMNS[:4],
            "average_jaccard_similarity",
            "average_exact_action_match_rate",
        )
        data = load_mean_csv(csv_path, columns)
        plot_plugin_error(data, output / "synthetic1_delta_vs_noise.pdf", experiment)
        plot_theorem2(data, output / "synthetic1_theorem2_gap_vs_rhs.pdf", experiment)
        save_table_pdf(
            output / "action_agreement.pdf",
            ["Noise scale", "Mean Jaccard similarity", "Exact action-match rate"],
            [
                [f"{sigma:g}", f"{jaccard:.4f}", f"{match:.4f}"]
                for sigma, jaccard, match in zip(
                    data["noise_sigma"],
                    data["average_jaccard_similarity"],
                    data["average_exact_action_match_rate"],
                )
            ],
        )
    elif experiment == "nonlinear":
        data = load_mean_csv(csv_path, REQUIRED_COLUMNS)
        plot_plugin_error(data, output / "nonlinear_plugin_error_vs_noise.pdf", experiment)
        plot_theorem2(data, output / "nonlinear_theorem2_gap_vs_bound.pdf", experiment)
        plot_corollary1(data, output / "nonlinear_loss_vs_bound.pdf")
    else:
        raise ValueError(f"Unknown experiment: {experiment}")


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("linear", "nonlinear"))
    parser.add_argument("--input", type=Path, required=True, help="Seed-mean CSV.")
    parser.add_argument("--output", type=Path, help="Defaults to the input CSV directory.")
    args = parser.parse_args(argv)
    plot_csv(args.input, args.output or args.input.parent, args.experiment)


if __name__ == "__main__":
    main()
