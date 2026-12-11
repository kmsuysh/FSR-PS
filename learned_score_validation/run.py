"""Measure learned FSR-PS score error and the associated trajectory-conditioned bounds."""

import argparse
import csv
from collections import defaultdict
import os
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from statistics import fmean

from common.diagnostic_config import Config
from policy_comparison import benchmark as bm
from .metrics import evaluate
from .plots import plot


V_GRID = (.001, .01, .1, 1., 10., 30., 50., 100., 300., 500., 1000.)


def settings(study, smoke):
    if study == "v-sweep":
        return [(1.5, 1.5, v) for v in ((.001, 100., 1000.) if smoke else V_GRID)]
    grid = (0., 1.5, 2.) if smoke else sorted({round(.2*i, 1) for i in range(11)} | {1.5})
    return sorted({(ab, 1.5, 100.) for ab in grid} | {(1.5, ab, 100.) for ab in grid})


def checkpoint(path, rows):
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        temp = f.name
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("heterogeneity", "v-sweep"))
    parser.add_argument("--output", type=Path, help="Experiment directory containing the CSV and PDFs.")
    parser.add_argument("--smoke", action="store_true", help="Use short trajectories and a reduced grid.")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate PDFs from the completed CSV.")
    args = parser.parse_args()
    cfg = Config()
    if args.smoke:
        cfg = replace(cfg, K=8, T=200, warmup=20, train_length=1600, train_burnin=200, seeds=(0, 1))
    suffix = "_smoke" if args.smoke else ""
    output = args.output or Path("outputs") / "learned_score_validation" / (args.study + suffix)
    output.mkdir(parents=True, exist_ok=True)
    table = output / (args.study.replace("-", "_") + suffix + "_by_seed.csv")
    rows = []
    if table.exists():
        with table.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    if rows and args.study == "heterogeneity":
        exact_rows = [row for row in rows if row.get("theorem2_lhs_gap_raw")]
        if args.plot_only and len(exact_rows) != len(rows):
            parser.error("Some saved rows lack the optimal benchmark. Run learned-scores without --plot-only to compute it.")
        rows = exact_rows
    conditions = settings(args.study, args.smoke)
    expected = {(a, b, v, seed) for a, b, v in conditions for seed in cfg.seeds}
    completed = {(float(r["a"]), float(r["b"]), float(r["V"]), int(r["seed"])) for r in rows}
    if len(completed) != len(rows) or not completed.issubset(expected):
        raise ValueError(f"Unexpected or duplicate run in {table}. Choose a fresh output directory.")
    if args.plot_only and completed != expected:
        parser.error(f"Plotting requires all {len(expected)} measurements in {table} (found {len(rows)}).")
    obsolete = {key for key in rows[0] if key.startswith("carryover_")} if rows else set()
    if obsolete:
        for row in rows:
            for field in obsolete:
                del row[field]
        checkpoint(table, rows)
    predictors = {}
    for a, b, v in conditions:
        env = bm.make_environment(replace(cfg, V_dpp=v), a, b)
        for seed in cfg.seeds:
            if (a, b, v, seed) in completed:
                continue
            if a not in predictors:
                training_env = bm.make_environment(cfg, a, 0.)
                model = output / ("predictors" + suffix) / f"a{a:g}.npz"
                predictors[a] = bm.fit_predictor(training_env, model)
            print(f"[{len(rows)+1}/{len(expected)}] a={a:g}, b={b:g}, V={v:g}, seed={seed}", flush=True)
            rows.append(evaluate(env, predictors[a], seed, exact=args.study == "heterogeneity"))
            checkpoint(table, rows)
    if not args.plot_only or obsolete:
        # Average each trajectory-level statistic over seeds at a fixed setting.
        groups = defaultdict(list)
        for row in rows:
            groups[float(row["a"]), float(row["b"]), float(row["V"])].append(row)
        measures = [name for name in rows[0] if name not in {"a", "b", "V", "seed", "action_hash"}]
        summaries = []
        for (a, b, v), group in sorted(groups.items()):
            summary = dict(a=a, b=b, V=v, n_seeds=len(group))
            summary.update({name + "_mean": fmean(float(r[name]) for r in group) for name in measures})
            summaries.append(summary)
        checkpoint(table.with_name(table.name.replace("_by_seed", "_summary")), summaries)
    plot(rows, args.study, output)
    print(f"Results saved in {output.resolve()}")


if __name__ == "__main__":
    main()
