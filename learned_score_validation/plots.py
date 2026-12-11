"""Plot mean diagnostics across evaluation seeds from saved measurements."""

import math
from collections import defaultdict
from statistics import fmean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


STYLE = {"font.family": "serif", "font.serif": ["Times New Roman"],
         "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.unicode_minus": False,
         "axes.linewidth": .72, "font.size": 9, "axes.labelsize": 10}


def plot_v(points, output):
    x, drift, error = zip(*points)
    with plt.style.context("default"), mpl.rc_context({**STYLE, "axes.linewidth": .8}):
        fig, ax = plt.subplots(figsize=(3.35, 2.18))
        fig.subplots_adjust(left=.18, right=.975, top=.84, bottom=.22)
        ax.plot(x, drift, "o-", color="#20639B", lw=.85, ms=3.2, label=r"$B/V$")
        ax.plot(x, error, "s-", color="#E69F00", lw=.85, ms=3.2, label=r"$2\widehat{\Delta}_T$")
        ax.set(xscale="log", yscale="log", xlim=(.00063, 1600), ylim=(1e-5, 55))
        ax.set_xticks([10.**i for i in range(-3, 4)])
        ax.set_yticks([1e-5, 1e-3, .1, 10])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r"$V$", labelpad=1)
        ax.tick_params(labelsize=9, pad=1.5, width=.6, length=2.5)
        ax.grid(True, which="major", color=".78", linewidth=.5)
        ax.set_axisbelow(True)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
                   fontsize=9, handlelength=1.4, columnspacing=.85, handletextpad=.3)
        fig.savefig(output / "synthetic_v_reward_terms.pdf", format="pdf", facecolor="white")
        plt.close(fig)


def plot_panels(groups, fields, labels, ylabel, filename, output):
    single = len(fields) == 1
    values = [value[field] for value in groups.values() for field in fields]
    with plt.style.context("default"), mpl.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.81), sharey=True)
        fig.subplots_adjust(left=.216, right=.976, bottom=.126, top=.849, hspace=.67)
        for axis, ax in enumerate(axes):
            keys = sorted((k for k in groups if k[1-axis] == 1.5), key=lambda k: k[axis])
            x = [k[axis] for k in keys]
            for index, (field, label) in enumerate(zip(fields, labels)):
                bound = single or index == 1
                ax.plot(x, [groups[k][field] for k in keys], "s--" if bound else "o-",
                        color="tab:orange" if bound else "tab:blue", ms=3.2, lw=.9, label=label)
            ax.set_xlim(-.055, 2.055)
            ax.set_xticks([0, .5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
            ax.set_xlabel([r"(a) Sensitivity heterogeneity $a$",
               r"(b) Variability heterogeneity $b$"][axis], fontsize=9, labelpad=2)
            ax.tick_params(labelsize=9, width=.6, length=3, pad=2)
            ax.set_axisbelow(True)
            ax.grid(color=".94", linewidth=.55)
            if min(values) > 0:
                ax.set_yscale("log")
                ax.yaxis.set_minor_locator(NullLocator())
                if single:
                    lo, hi = min(values)/1.16, max(values)*1.18
                    ax.set_ylim(lo, hi)
                    ticks = [v for v in [.03, .05, .1, .2, .3, .5, 1.] if lo <= v <= hi]
                    if ticks:
                        ax.yaxis.set_major_locator(FixedLocator(ticks))
                        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            else:
                ax.axhline(0, color=".6", ls=":", lw=.6, zorder=1)
        fig.text(.065, .514, ylabel, rotation=90, ha="center", va="center", fontsize=10)
        legend = fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                            bbox_to_anchor=(.56, .999), frameon=True, fontsize=8.8,
                            handlelength=1.65, handletextpad=.5, borderpad=.32, labelspacing=.22)
        legend.get_frame().set(edgecolor=".82", facecolor="white", linewidth=.65, alpha=1)
        fig.savefig(output / filename, format="pdf", facecolor="white")
        plt.close(fig)


def plot(rows, study, output):
    """Each row represents one seed. All bound terms are in original reward units."""
    from common.plot_style import require_times_new_roman
    require_times_new_roman()
    groups = defaultdict(list)
    if study == "v-sweep":
        for row in rows:
            groups[float(row["V"])].append(row)
        points = [(v, fmean(float(r["B_over_V"]) for r in g), fmean(float(r["two_Delta_T"]) for r in g))
                  for v, g in sorted(groups.items())]
        plot_v(points, output)
        return
    for row in rows:
        groups[float(row["a"]), float(row["b"])].append(row)
    error = r"$\widehat{\Delta}_T$"
    bound = r"$B/V+2\widehat{\Delta}_T$"
    loss = r"Prediction loss $-\frac{1}{2}U^\star$"
    specs = [
        (("Delta_T_empirical",), ("Empirical plug-in error",), error, "fsr_empirical_plugin_error.pdf"),
        (("theorem2_lhs_gap_raw", "theorem2_rhs_raw"),
         (r"Priced gap to $\widehat{r}_{T,\mathrm{tc}}^\star$", bound),
         r"$\widehat{d}_T^\star$", "fsr_theorem2_reward_gap_bound.pdf"),
        (("loss_minus_half_U_star_raw", "corollary1_correction_rhs_raw"),
         (loss, r"$\frac{1}{2}(B/V+2\widehat{\Delta}_T)$"), loss, "fsr_corollary1_loss_bound.pdf"),
    ]
    for fields, labels, ylabel, filename in specs:
        means = {key: {field: fmean(float(row[field]) for row in g) for field in fields}
                 for key, g in groups.items()}
        if not all(math.isfinite(v) for group in means.values() for v in group.values()):
            raise ValueError(f"Nonfinite plotted value for {filename}")
        plot_panels(means, fields, labels, ylabel, filename, output)
