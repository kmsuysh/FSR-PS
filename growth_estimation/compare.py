"""Compare known and training-estimated AR(1) coefficients on matched FSR-PS traces."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import numpy as np

from common.diagnostic_config import Config
from policy_comparison import benchmark as bm


def training_inputs(env):
    cfg = env.cfg
    rng = np.random.default_rng(bm.seed_of(cfg.environment_seed, 301, 100, 100))
    innovation = rng.normal(size=(cfg.train_length, cfg.K))
    inputs = bm.ar1(innovation, env.tau2, cfg.rho)[cfg.train_burnin:]
    return inputs[:int(0.8 * len(inputs))]


def estimate_coefficients(inputs):
    previous, current = inputs[:-1], inputs[1:]
    previous = previous - previous.mean(axis=0)
    current = current - current.mean(axis=0)
    denominator = np.sum(previous**2, axis=0)
    if np.any(denominator <= 1e-12):
        raise ValueError("Insufficient training variance for AR(1) regression")
    raw = np.sum(previous * current, axis=0) / denominator
    return raw, np.clip(raw, 1e-6, 1.0 - 1e-6)


def run(output, smoke):
    cfg = Config()
    if smoke:
        cfg = replace(cfg, K=8, T=200, warmup=40, train_length=1000,
                      train_burnin=100, seeds=(0,))
    output.mkdir(parents=True, exist_ok=True)
    training_env = bm.make_environment(cfg, bm.base_a, 0.0)
    predictor = bm.fit_predictor(training_env)
    raw, estimated = estimate_coefficients(training_inputs(training_env))
    bm.write_csv(output / "rho_estimates.csv", [
        {"feature": k, "rho_true": cfg.rho, "rho_unclipped": raw[k], "rho_estimated": estimated[k]}
        for k in range(cfg.K)
    ])

    env = bm.make_environment(cfg, bm.base_a, bm.base_b)
    # Only the controller's age factor and variance update see the estimated rho.
    # Generate all observations and reception draws under the original environment.
    estimated_env = replace(env, cfg=replace(cfg, rho=estimated))
    by_seed, differences = [], []
    for seed in cfg.seeds:
        trace = bm.make_trace(env, seed, bm.base_delta)
        pair = []
        for name, policy_env in (("known", env), ("estimated", estimated_env)):
            result = bm.policy_rollout("FSR-PS", policy_env, predictor, trace, seed)
            pair.append(dict(seed=seed, rho_mode=name, discrepancy_pct=result["discrepancy_percent"],
                             mean_cost=result["average_cost"], action_hash=result["action_hash"]))
        known, estimate = pair
        by_seed.extend(pair)
        differences.append(dict(seed=seed, discrepancy_change_pp=estimate["discrepancy_pct"] - known["discrepancy_pct"],
                                mean_cost_change=estimate["mean_cost"] - known["mean_cost"]))

    summary = []
    for name in ("known", "estimated"):
        group = [row for row in by_seed if row["rho_mode"] == name]
        summary.append(dict(rho_mode=name, n_seeds=len(group),
                            discrepancy_pct=fmean(row["discrepancy_pct"] for row in group),
                            mean_cost=fmean(row["mean_cost"] for row in group)))
    bm.write_csv(output / "rho_by_seed.csv", by_seed)
    bm.write_csv(output / "rho_paired.csv", differences)
    bm.write_csv(output / "rho_summary.csv", summary)


def render(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output / "rho_summary.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = {row["rho_mode"]: row for row in csv.DictReader(source)}
    values = []
    for key, label in (("known", "Ground truth"), ("estimated", "Training estimate")):
        row = rows[key]
        values.append([label, f"{float(row['discrepancy_pct']):.4f}", f"{float(row['mean_cost']):.4f}"])
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(5.7, 1.1), layout="constrained")
        ax.axis("off")
        table = ax.table(cellText=values, colLabels=["AR(1) coefficient", "Discrepancy (%)", "Mean cost"],
                         cellLoc="center", loc="center", edges="horizontal")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.25)
        for (i, _), cell in table.get_celld().items():
            cell.set_linewidth(0.45)
            if i == 0:
                cell.set_text_props(weight="bold")
        fig.savefig(output / "rho_summary.pdf", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Destination directory (default: outputs/growth_estimation).")
    parser.add_argument("--smoke", action="store_true", help="Use a small design to check execution.")
    parser.add_argument("--plot-only", action="store_true", help="Render the PDF from rho_summary.csv.")
    args = parser.parse_args()
    output = args.output or Path("outputs/growth_estimation")
    if args.output is None and args.smoke:
        output /= "smoke"
    if not args.plot_only:
        run(output, args.smoke)
    render(output)


if __name__ == "__main__":
    main()
