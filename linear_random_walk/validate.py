"""Linear Random-Walk diagnostic.

The shared random-walk environment is defined in
``experiment_environments.py``.  The diagnostic compares the realized
squared stale-input prediction discrepancy

    (f(x_{t+1}) - f(x_hat_{t+1}))^2

to sum_k (1 - q_{k,t} p_{k,t}) w_k^2 sigma_k^2 A_{k,t}.  These are the two
rows of the paper table; the common factor 1/2 in the loss definition has
been cancelled from both sides.  The table is also saved as CSV and PDF.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common.tables import save_table_pdf
from common.experiment_environments import LinearRandomWalkEnvironment


# ---------------------------------------------------------------------------
# Reproducible experiment settings
# ---------------------------------------------------------------------------
ENVIRONMENT_SEED = 42
seed_mode = True  # False: seed 0 only; True: seeds 0--9.


def rollout_seeds() -> tuple[int, ...]:
    return tuple(range(10)) if seed_mode else (0,)

T = 5_000
K = 30
G_MAX = 100.0
ETA_LEVELS = tuple(float(eta) for eta in range(1, 11))
V_DPP = 30.0
INSTANTANEOUS_BUDGET = 10.0
SCALE_OF_LINEAR_WEIGHTS = 0.15
VARIANCE_MIN = 1e-2
VARIANCE_MAX = 9e-2
AOI_MAX = 5_000.0
TRANSMISSION_SUCCESS_PROBABILITY = 0.5
TRANSMISSION_MODE = "change"  # "fixed" or balanced time-varying "change".
COST_MIN = 0.30
COST_MAX = 1.60
ETA_REFERENCE = 6.0
def make_environment(k: int) -> LinearRandomWalkEnvironment:
    """Build the static model from the notebook's controlled random seed."""
    return LinearRandomWalkEnvironment.create(
        k=k,
        seed=ENVIRONMENT_SEED,
        g_max=G_MAX,
        instantaneous_budget=INSTANTANEOUS_BUDGET,
        weight_scale=SCALE_OF_LINEAR_WEIGHTS,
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
    """Exact dynamic-programming 0--1 knapsack for one DPP slot."""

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


def make_probability_trace(
    env: LinearRandomWalkEnvironment, horizon: int, mode: str
) -> np.ndarray:
    """Create a fixed or balanced time-varying transmission-probability trace."""

    if mode == "fixed":
        return np.full((horizon, env.K), env.base_success_probability, dtype=float)
    if mode != "change":
        raise ValueError(f"Unknown transmission mode: {mode}")

    # This reproduces the notebook's pair construction: each source has mean
    # transmission probability exactly 0.5 over an even horizon.
    # Continue the same pseudo-random sequence that constructs the notebook's
    # base environment (weight, variability, then cost), so the default trace
    # is reproducible from the original experiment as well.
    rng = np.random.default_rng(ENVIRONMENT_SEED)
    rng.normal(0.0, SCALE_OF_LINEAR_WEIGHTS, size=env.K)
    rng.uniform(VARIANCE_MIN, VARIANCE_MAX, size=env.K)
    rng.uniform(COST_MIN, COST_MAX, size=env.K)
    pair_count = horizon // 2
    sampled = rng.uniform(0.1, 0.9, size=(pair_count, env.K))
    probability = np.concatenate((sampled, 1.0 - sampled), axis=0)
    if horizon % 2:
        probability = np.vstack(
            (probability, np.full((1, env.K), 0.5, dtype=float))
        )
    for k in range(env.K):
        probability[:, k] = probability[rng.permutation(horizon), k]
    if horizon % 2 == 0 and not np.allclose(probability.mean(axis=0), 0.5):
        raise AssertionError("Balanced probability trace does not have mean 0.5.")
    return probability


def make_seed_trace(
    env: LinearRandomWalkEnvironment,
    probability: np.ndarray,
    horizon: int,
    rollout_seed: int,
) -> dict[str, np.ndarray]:
    """Generate one random-walk and Bernoulli-success trace for a rollout."""

    rng_x = np.random.default_rng(np.random.SeedSequence([rollout_seed, 3, 0]))
    x = np.zeros((horizon + 1, env.K), dtype=float)
    x[0] = rng_x.normal(0.0, 1.0, size=env.K)
    for t in range(1, horizon + 1):
        x[t] = x[t - 1] + np.sqrt(env.variability) * rng_x.standard_normal(env.K)

    rng_success = np.random.default_rng(np.random.SeedSequence([rollout_seed, 3, 1]))
    return {
        "x": x,
        "probability": probability,
        "success": rng_success.random((horizon, env.K)) < probability,
    }


def run_one(
    env: LinearRandomWalkEnvironment,
    trace: dict[str, np.ndarray],
    horizon: int,
    eta: float,
    V: float,
) -> dict[str, float]:
    """Return the two time averages used in the linear random-walk table.

    Scheduling uses only source score, channel probability, cost, and the
    virtual queue.  The next random-walk innovation is not observed before the
    action; it is used only after the action to compute the theorem's LHS.
    """

    eta = min(float(eta), env.instantaneous_budget)
    cached_x = trace["x"][0].copy()
    age = np.ones(env.K, dtype=float)
    queue = 0.0

    actual_discrepancy_sum = 0.0
    expected_residual_sum = 0.0

    for t in range(horizon):
        x_next = trace["x"][t + 1]
        p_t = trace["probability"][t]
        raw_g = env.raw_score(age)
        score = env.fsr_ps_score(age)

        queue_t = queue
        utility = float(V) * p_t * score - queue_t * env.cost
        action, _ = knapsack_selection(utility, env.cost, env.instantaneous_budget)
        action_cost = float(np.dot(action, env.cost))
        success = np.asarray(action, dtype=bool) & trace["success"][t]
        next_cached_x = cached_x.copy()
        next_cached_x[success] = x_next[success]

        fresh_output = env.output(x_next)
        cached_output = env.output(next_cached_x)
        actual_discrepancy = (fresh_output - cached_output) ** 2
        residual_sum = float(np.sum((1.0 - action * p_t) * raw_g))

        # E[(f(x)-f(x_hat))^2 | F_t, q_t]
        #   = sum_k (1-q_k p_k) w_k^2 sigma_k^2 A_k.
        actual_discrepancy_sum += actual_discrepancy
        expected_residual_sum += residual_sum

        queue = max(queue_t + action_cost - eta, 0.0)
        cached_x = next_cached_x
        age = np.where(success, 1.0, age + 1.0)

    return {
        "eta": eta,
        "empirical_squared_discrepancy": actual_discrepancy_sum / horizon,
        "analytic_raw_residual_risk": expected_residual_sum / horizon,
    }


def printed_squared_units(full_precision: float) -> float:
    """Express the four-decimal half-loss in squared units for the paper table.

    The measurement CSV always contains the full-precision squared-unit values.
    """
    return 2.0 * round(full_precision / 2.0, 4)


def print_result_table(
    rows: list[dict[str, float]], eta_levels: tuple[float, ...], seeds: tuple[int, ...]
) -> None:
    """Print the seed-averaged Table 5 quantities without saving a data file."""

    labels = (
        ("Empirical squared stale-input prediction discrepancy", "empirical_squared_discrepancy"),
        ("Analytic raw residual stale risk", "analytic_raw_residual_risk"),
    )
    metric_width = max(len("Metric"), *(len(label) for label, _ in labels))
    column_width = 10
    header = f"{'Metric':<{metric_width}}" + "".join(
        f"{'eta=' + f'{eta:g}':>{column_width}}" for eta in eta_levels
    )
    separator = "-" * len(header)

    print()
    print(
        f"Linear Random-Walk Stale-Risk Validation "
        f"(policy=FSR-PS, V={V_DPP:g}, seeds={','.join(map(str, seeds))})"
    )
    print(separator)
    print(header)
    print(separator)
    for label, key in labels:
        values = [
            float(np.mean([row[key] for row in rows if row["eta"] == eta]))
            for eta in eta_levels
        ]
        print(f"{label:<{metric_width}}" + "".join(
            f"{printed_squared_units(value):>{column_width}.4f}" for value in values
        ))
    print(separator)
    print(
        "FSR-PS results in the linear random-walk setting: empirical squared "
        "discrepancy and analytic residual stale risk."
    )


OUTPUT_ROOT = Path("outputs/linear_random_walk")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Use K=6, T=60, and eta=1,2,3."
    )
    parser.add_argument("--output", type=Path, help="Directory for the table data.")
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
    eta_levels = (1.0, 2.0, 3.0) if args.smoke else ETA_LEVELS

    env = make_environment(k)
    rows: list[dict[str, float]] = []

    seeds = rollout_seeds()
    if args.rollout_seed is not None:
        seeds = (args.rollout_seed,)
    total_jobs = len(seeds) * len(eta_levels)
    job_index = 0
    probability = make_probability_trace(env, horizon, TRANSMISSION_MODE)
    for rollout_seed in seeds:
        trace = make_seed_trace(env, probability, horizon, rollout_seed)
        for eta in eta_levels:
            job_index += 1
            print(
                f"[{job_index}/{total_jobs}] seed={rollout_seed}, eta={eta:g}",
                flush=True,
            )
            rows.append(run_one(env, trace, horizon, eta, V_DPP))

    print_result_table(rows, eta_levels, seeds)
    mean_rows = []
    for eta in eta_levels:
        selected = [row for row in rows if row["eta"] == eta]
        mean_rows.append({
            key: float(np.mean([row[key] for row in selected])) for key in selected[0]
        })
    with (output / "residual_risk.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mean_rows[0]))
        writer.writeheader()
        writer.writerows(mean_rows)
    save_table_pdf(
        output / "residual_risk.pdf",
        [r"Budget $\eta$", "Empirical squared discrepancy", "Analytic residual stale risk"],
        [
            [f"{row['eta']:g}", f"{printed_squared_units(row['empirical_squared_discrepancy']):.4f}",
             f"{printed_squared_units(row['analytic_raw_residual_risk']):.4f}"]
            for row in mean_rows
        ],
    )


if __name__ == "__main__":
    main()
