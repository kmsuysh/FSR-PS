"""Controlled Stale-Risk Perturbation Validation.

The shared controlled-score environment is defined in
``experiment_environments.py``.

For every noise level, the scheduler observes

    g_hat[k, t] = clip(g[k, t] + sigma * Z[k, t], 0, G_MAX),

where the same standard-normal trace Z is reused across noise levels.  The runner saves the diagnostic plots and action-agreement table.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .plot import plot_csv
from common.experiment_environments import ControlledStaleRiskEnvironment


# ---------------------------------------------------------------------------
# Reproducible experiment settings
# ---------------------------------------------------------------------------
ENVIRONMENT_SEED = 77
seed_mode = True  # False: seed 0 only; True: seeds 0--9.


def rollout_seeds() -> tuple[int, ...]:
    return tuple(range(10)) if seed_mode else (0,)

T = 5_000
K = 30
G_MAX = 100.0
ETA = 3.0
V_DPP = 100.0
INSTANTANEOUS_BUDGET = 10.0
SCALE_OF_FEATURE_WEIGHTS = 0.15
VARIANCE_MIN = 1e-2
VARIANCE_MAX = 9e-2
COST_MIN = 0.30
COST_MAX = 1.60
ETA_REFERENCE = 6.0
TRANSMISSION_SUCCESS_PROBABILITY = 0.5
AOI_MAX = 5_000.0
NOISE_LEVELS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5)


def make_environment(k: int, eta: float) -> ControlledStaleRiskEnvironment:
    """Create the common environment once from the notebook parameters."""
    return ControlledStaleRiskEnvironment.create(
        k=k,
        eta=eta,
        seed=ENVIRONMENT_SEED,
        g_max=G_MAX,
        instantaneous_budget=INSTANTANEOUS_BUDGET,
        feature_weight_scale=SCALE_OF_FEATURE_WEIGHTS,
        variability_low=VARIANCE_MIN,
        variability_high=VARIANCE_MAX,
        cost_low=COST_MIN,
        cost_high=COST_MAX,
        eta_reference=ETA_REFERENCE,
        transmission_probability=TRANSMISSION_SUCCESS_PROBABILITY,
        aoi_max=AOI_MAX,
    )


def knapsack_selection(
    value: np.ndarray, cost: np.ndarray, budget: float, scale: int = 100
) -> tuple[np.ndarray, float]:
    """Solve the per-slot 0--1 knapsack used by the DPP controller."""

    value = np.asarray(value, dtype=float)
    cost = np.asarray(cost, dtype=float)
    weights = np.rint(cost * scale).astype(int)
    capacity = int(np.rint(float(budget) * scale))
    action = np.zeros(value.size, dtype=np.uint8)
    if capacity <= 0 or value.size == 0:
        return action, 0.0

    dp = np.zeros(capacity + 1, dtype=float)
    keep = np.zeros((value.size, capacity + 1), dtype=bool)
    for k, (item_value, weight) in enumerate(zip(value, weights)):
        if item_value <= 0.0 or weight > capacity:
            continue
        if weight <= 0:
            action[k] = 1
            dp += item_value
            continue
        candidate = dp[:-weight] + item_value
        better = candidate > dp[weight:]
        if np.any(better):
            next_dp = dp.copy()
            next_dp[weight:][better] = candidate[better]
            keep[k, weight:][better] = True
            dp = next_dp

    remaining = capacity
    for k in range(value.size - 1, -1, -1):
        if keep[k, remaining]:
            action[k] = 1
            remaining -= weights[k]
    return action, float(dp[capacity])


def uniform_plugin_error(
    true_score: np.ndarray,
    plugin_score: np.ndarray,
    probability: np.ndarray,
    cost: np.ndarray,
    budget: float,
) -> float:
    """Per-slot uniform plug-in error used in the DPP theorem."""

    signed_value = probability * (true_score - plugin_score)
    _, positive = knapsack_selection(signed_value, cost, budget)
    _, negative = knapsack_selection(-signed_value, cost, budget)
    return max(positive, negative)


def exact_priced_benchmark(
    true_score: np.ndarray,
    probability: np.ndarray,
    cost: np.ndarray,
    queue_trace: np.ndarray,
    eta: float,
    V: float,
    instantaneous_budget: float,
) -> tuple[float, np.ndarray]:
    """Exact same-state, average-budget priced benchmark used by the bound.

    The benchmark receives the DPP queue trace but never the plug-in score.
    It is therefore purely an after-the-rollout theorem diagnostic.
    """

    horizon, k = true_score.shape
    cost_trace = np.broadcast_to(np.asarray(cost, dtype=float), (horizon, k))
    objective = -(
        probability * true_score
        - (queue_trace[:, None] / float(V)) * cost_trace
    ).reshape(-1)

    variables = np.arange(horizon * k, dtype=int)
    slot_rows = np.repeat(np.arange(horizon, dtype=int), k)
    global_row = np.full(horizon * k, horizon, dtype=int)
    matrix = coo_matrix(
        (
            np.concatenate((cost_trace.reshape(-1), cost_trace.reshape(-1))),
            (
                np.concatenate((slot_rows, global_row)),
                np.concatenate((variables, variables)),
            ),
        ),
        shape=(horizon + 1, horizon * k),
    ).tocsr()
    upper = np.r_[
        np.full(horizon, float(instantaneous_budget)),
        float(eta) * horizon,
    ]
    result = milp(
        c=objective,
        integrality=np.ones(horizon * k, dtype=np.int8),
        bounds=Bounds(np.zeros(horizon * k), np.ones(horizon * k)),
        constraints=LinearConstraint(
            matrix, np.full(horizon + 1, -np.inf), upper
        ),
        options={"time_limit": 2400, "mip_rel_gap": 1e-4},
    )
    if not result.success:
        raise RuntimeError(
            "The exact priced benchmark failed: "
            f"status={result.status}, message={result.message}"
        )

    action = np.rint(result.x).astype(np.uint8).reshape(horizon, k)
    slot_cost = np.sum(action * cost_trace, axis=1)
    unpriced_reward = np.sum(action * probability * true_score, axis=1)
    gamma = (queue_trace / float(V)) * (slot_cost - float(eta))
    return float(np.mean(unpriced_reward - gamma)), action


def make_experiment_trace(
    env: ControlledStaleRiskEnvironment, horizon: int, rollout_seed: int
) -> dict[str, np.ndarray]:
    """Generate exogenous traces once, then reuse them for every sigma."""

    probability = np.tile(env.transmission_probability, (horizon, 1))
    rng_success = np.random.default_rng(np.random.SeedSequence([rollout_seed, 1, 1]))
    rng_noise = np.random.default_rng(np.random.SeedSequence([rollout_seed, 1, 2]))
    return {
        "probability": probability,
        "success": (rng_success.random((horizon, env.K)) < probability),
        "noise_z": rng_noise.standard_normal((horizon, env.K)),
    }


def run_one(
    env: ControlledStaleRiskEnvironment,
    trace: dict[str, np.ndarray],
    horizon: int,
    noise_sigma: float,
    V: float,
) -> dict[str, float]:
    """Run one rollout and return only plot and action-table quantities."""

    age = np.ones(env.K, dtype=float)
    queue = 0.0
    queue_trace = np.zeros(horizon, dtype=float)
    true_score_trace = np.zeros((horizon, env.K), dtype=float)
    plugin_actions = np.zeros((horizon, env.K), dtype=np.uint8)

    reward_sum = 0.0
    plugin_error_sum = 0.0

    for t in range(horizon):
        p_t = trace["probability"][t]
        _, g, g_hat = env.scores(age, noise_sigma, trace["noise_z"][t])

        queue_trace[t] = queue
        utility = float(V) * p_t * g_hat - queue * env.cost
        action, _ = knapsack_selection(utility, env.cost, env.instantaneous_budget)
        plugin_actions[t] = action
        action_cost = float(np.dot(action, env.cost))
        success = np.asarray(action, dtype=bool) & trace["success"][t]

        true_score_trace[t] = g
        reward_sum += float(np.sum(action * p_t * g))
        plugin_error_sum += uniform_plugin_error(
            g, g_hat, p_t, env.cost, env.instantaneous_budget
        )

        queue = max(queue + action_cost - env.eta, 0.0)
        age = np.where(success, 1.0, age + 1.0)

    benchmark_priced_reward, benchmark_actions = exact_priced_benchmark(
        true_score_trace,
        trace["probability"],
        env.cost,
        queue_trace,
        env.eta,
        V,
        env.instantaneous_budget,
    )

    fixed_scale = env.fixed_scale
    delta_scaled = plugin_error_sum / horizon
    scheduler_reward_scaled = reward_sum / horizon
    B_dpp = 0.5 * max(
        env.eta**2, (env.instantaneous_budget - env.eta) ** 2
    )
    B_over_V_scaled = B_dpp / float(V)
    theorem2_gap_scaled = benchmark_priced_reward - scheduler_reward_scaled
    theorem2_rhs_scaled = B_over_V_scaled + 2.0 * delta_scaled

    plugin_bool = plugin_actions.astype(bool)
    benchmark_bool = benchmark_actions.astype(bool)
    intersection = np.sum(plugin_bool & benchmark_bool, axis=1)
    union = np.sum(plugin_bool | benchmark_bool, axis=1)
    slot_jaccard = np.divide(
        intersection,
        union,
        out=np.ones(horizon, dtype=float),
        where=union > 0,
    )
    exact_match = np.all(plugin_bool == benchmark_bool, axis=1)

    return {
        "noise_sigma": noise_sigma,
        "empirical_plugin_error_delta_raw": fixed_scale * delta_scaled,
        "theorem2_gap_raw": fixed_scale * theorem2_gap_scaled,
        "theorem2_rhs_raw": fixed_scale * theorem2_rhs_scaled,
        "average_jaccard_similarity": float(np.mean(slot_jaccard)),
        "average_exact_action_match_rate": float(np.mean(exact_match)),
    }


def summarize(rows: list[dict[str, float]]) -> dict[str, np.ndarray]:
    """Average each diagnostic over the configured rollout seeds."""

    metrics = (
        "empirical_plugin_error_delta_raw",
        "theorem2_gap_raw",
        "theorem2_rhs_raw",
        "average_jaccard_similarity",
        "average_exact_action_match_rate",
    )
    summary = {"noise_sigma": np.asarray(NOISE_LEVELS, dtype=float)}
    for metric in metrics:
        summary[metric] = np.asarray(
            [
                np.mean([row[metric] for row in rows if row["noise_sigma"] == sigma])
                for sigma in NOISE_LEVELS
            ],
            dtype=float,
        )
    return summary


def print_action_table(summary: dict[str, np.ndarray]) -> None:
    """Print the compact action-agreement table used in the paper."""

    noise = summary["noise_sigma"]
    labels = ["sigma=0" if sigma == 0.0 else f"{sigma:g}" for sigma in noise]
    rows = (
        ("Average Jaccard similarity", summary["average_jaccard_similarity"]),
        ("Average exact action-match rate", summary["average_exact_action_match_rate"]),
    )
    metric_width = max(len("Metric"), *(len(label) for label, _ in rows))
    column_width = 10
    header = f"{'Metric':<{metric_width}}" + "".join(
        f"{label:>{column_width}}" for label in labels
    )
    separator = "-" * len(header)

    print()
    print("Plug-in action versus priced trajectory-conditioned benchmark")
    print(separator)
    print(header)
    print(separator)
    for label, values in rows:
        print(f"{label:<{metric_width}}" + "".join(
            f"{value:>{column_width}.4f}" for value in values
        ))
    print(separator)
    print(
        "Action-level agreement between the plug-in policy and the priced "
        "trajectory-conditioned benchmark under controlled score perturbations."
    )


OUTPUT_ROOT = Path("outputs/controlled_score_perturbations/linear")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Use K=6 and T=60."
    )
    parser.add_argument("--output", type=Path, help="Directory for CSV data and PDFs.")
    parser.add_argument(
        "--rollout-seed", type=int,
        help="Override the rollout seed (default: use the source experiment settings).",
    )
    args = parser.parse_args()
    output = args.output or (OUTPUT_ROOT / "smoke" if args.smoke else OUTPUT_ROOT)
    if args.output is None and args.rollout_seed is not None:
        output = output / f"seed_{args.rollout_seed}"
    output.mkdir(parents=True, exist_ok=True)

    horizon = 60 if args.smoke else T
    k = 6 if args.smoke else K

    env = make_environment(k, ETA)
    rows: list[dict[str, float]] = []

    seeds = rollout_seeds()
    if args.rollout_seed is not None:
        seeds = (args.rollout_seed,)
    total_jobs = len(seeds) * len(NOISE_LEVELS)
    job_index = 0
    for rollout_seed in seeds:
        trace = make_experiment_trace(env, horizon, rollout_seed)
        for sigma in NOISE_LEVELS:
            job_index += 1
            print(
                f"[{job_index}/{total_jobs}] seed={rollout_seed}, sigma={sigma:g}"
            )
            rows.append({"rollout_seed": rollout_seed, **run_one(env, trace, horizon, sigma, V_DPP)})

    summary = summarize(rows)
    print_action_table(summary)
    with (output / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # The PDF renderer uses this shared column name for the same measured gap.
    summary["theorem2_lhs_gap_raw"] = summary["theorem2_gap_raw"]
    mean_csv = output / "seed_mean.csv"
    with mean_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(summary)
        writer.writerows(zip(*summary.values()))
    plot_csv(mean_csv, output, "linear")


if __name__ == "__main__":
    main()
