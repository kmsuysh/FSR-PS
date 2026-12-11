"""Validate the nonlinear theorem bounds under analytic-oracle score noise.

Before the rollout, one fixed reference scale is computed from the static
mean relevance, variability, and staleness factors.  A fixed standard-normal
trace then produces the scheduling score

    g_hat[k, t] = clip(g[k, t] / s_ref + sigma * Z[k, t], 0, cap).

The same environment, channel, transmission, and noise traces are reused at
all noise levels.  The noisy score selects the online DPP action, whereas the
clean fixed-scaled analytic score defines the trajectory benchmark and the
Theorem 2 plug-in error.  The theorem and Corollary 1 CSV values are reported
in the recovered raw domain.  Binary action trajectories are stored separately
in one compressed NPZ file.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass, replace
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .plot import plot_csv
from budget_control.sweep import (
    Config,
    Environment,
    ar1,
    knapsack_selection,
    seed_of,
    softmax,
    standardize,
)


# ---------------------------------------------------------------------------
# Experiment switches and representative values
# ---------------------------------------------------------------------------
seed_mode = True  # True: seeds 0--9 plus mean; False: seed 0 only.

base_a = 1.5
base_b = 1.5
base_delta = 0.8
base_eta = 3.0
base_V = 100.0


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path("outputs/controlled_score_perturbations/nonlinear")
VERSION = "nonlinear-theorem2-corollary1-analytic-oracle-fixed-noise-v4"
ROLLOUT_SEEDS = tuple(range(10)) if seed_mode else (0,)
SCORE_CAP = 1e6
NOISE_LEVELS = (
    0.0,
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.1,
    0.2,
    0.5,
)

GH_NODE, GH_WEIGHT = np.polynomial.hermite.hermgauss(9)
GH_NODE = math.sqrt(2.0) * GH_NODE
GH_WEIGHT = GH_WEIGHT / math.sqrt(math.pi)


@dataclass(frozen=True)
class FixedReference:
    """One pre-rollout score reference shared by every seed and noise level."""

    relevance_mean: float
    variability_mean: float
    staleness_mean: float
    scale: float


def make_environment(cfg: Config) -> Environment:
    rng = np.random.default_rng(cfg.environment_seed)
    h = standardize(rng.normal(size=cfg.K))
    r0 = rng.normal(size=cfg.K)
    candidate = r0.copy()
    best_correlation = float("inf")
    for _ in range(2000):
        proposed = rng.permutation(r0)
        correlation = abs(float(np.corrcoef(h, proposed)[0, 1]))
        if correlation < best_correlation:
            candidate = proposed.copy()
            best_correlation = correlation
    r = standardize(candidate)
    costs = np.round(rng.uniform(cfg.cost_low, cfg.cost_high, size=cfg.K), 2)
    matrix, _ = np.linalg.qr(rng.normal(size=(cfg.K, cfg.K)))
    theta = softmax(base_a * h)
    tau2 = cfg.tau0**2 * np.exp(base_b * r) / np.mean(np.exp(base_b * r))
    return Environment(cfg, base_a, base_b, theta, tau2, h, r, costs, matrix)


def make_trace(env: Environment, rollout_seed: int) -> dict[str, np.ndarray]:
    cfg = env.cfg
    if cfg.T % 2:
        raise ValueError("T must be even for balanced channel states.")

    innovation = np.random.default_rng(
        seed_of(cfg.environment_seed, 222, rollout_seed)
    ).normal(size=(cfg.T + 1, cfg.K))
    x = ar1(innovation, env.tau2, cfg.rho)
    rng = np.random.default_rng(seed_of(cfg.environment_seed, 232, rollout_seed))
    half = np.r_[
        np.full(cfg.T // 2, -1, dtype=np.int8),
        np.full(cfg.T // 2, 1, dtype=np.int8),
    ]
    channel_state = np.column_stack(
        [rng.permutation(half) for _ in range(cfg.K)]
    )
    probability = 0.5 + 0.5 * base_delta * channel_state.astype(float)
    return {
        "x": x,
        "p": probability,
        "uniform": rng.random((cfg.T, cfg.K)),
        # Reuse one standard-normal realization while sigma changes.
        "oracle_noise_z": np.random.default_rng(
            seed_of(cfg.environment_seed, 242, rollout_seed)
        ).standard_normal((cfg.T, cfg.K)),
    }


def true_ideal_score(
    env: Environment, cache: np.ndarray, age: np.ndarray
) -> np.ndarray:
    """Return the nonnegative analytic conditional stale-risk score."""

    rho_age = np.power(env.cfg.rho, np.asarray(age, dtype=float))
    conditional_mean = rho_age * cache
    conditional_variance = env.tau2 * np.maximum(1.0 - rho_age**2, 0.0)
    sample = (
        conditional_mean[None, :]
        + np.sqrt(conditional_variance)[None, :] * GH_NODE[:, None]
    )
    phi_gap = env.phi(sample) - env.phi(cache)[None, :]
    gap_moment = np.sum(GH_WEIGHT[:, None] * phi_gap**2, axis=0)
    return env.theta**2 * gap_moment


def estimate_fixed_reference(env: Environment) -> FixedReference:
    """Construct one analytic FSR-style reference before any rollout.

    The reference uses static feature averages only: the Gaussian-average
    Jacobian energy (relevance), stationary AR variance, and the expected
    stale factor under the baseline request and success rates.  It is never
    updated from a rollout, cache state, action, or noise realization.
    """

    cfg = env.cfg
    stationary_sample = np.sqrt(env.tau2)[None, :] * GH_NODE[:, None]
    sech2 = 1.0 / np.cosh(cfg.kappa * stationary_sample) ** 2
    phi_derivative = (
        1.0 + cfg.nonlinear_mix * cfg.kappa * sech2
    ) / (1.0 + cfg.nonlinear_mix)
    feature_relevance = env.theta**2 * np.sum(
        GH_WEIGHT[:, None] * phi_derivative**2,
        axis=0,
    )
    relevance_mean = float(np.mean(feature_relevance))
    variability_mean = float(np.mean(env.tau2))

    request_rate = min(cfg.eta / (cfg.K * float(np.mean(env.costs))), 1.0)
    success_rate = float(np.clip(0.5 * request_rate, 1e-6, 1.0))
    expected_rho_age = (
        success_rate * cfg.rho
        / (1.0 - (1.0 - success_rate) * cfg.rho)
    )
    staleness_mean = float(2.0 * (1.0 - expected_rho_age))
    scale = relevance_mean * variability_mean * staleness_mean
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Invalid fixed analytic reference scale: {scale}")
    return FixedReference(
        relevance_mean=relevance_mean,
        variability_mean=variability_mean,
        staleness_mean=staleness_mean,
        scale=scale,
    )


def scale_by_fixed_reference(
    raw_score: np.ndarray, fixed_reference: FixedReference
) -> np.ndarray:
    """Scale an analytic score without using its current feature sum."""

    value = np.maximum(np.asarray(raw_score, dtype=float), 0.0)
    return value / fixed_reference.scale


def selected_value(
    value: np.ndarray, cost: np.ndarray, budget: float
) -> tuple[np.ndarray, float]:
    action = knapsack_selection(value, cost, budget)
    return action, float(np.dot(action, np.asarray(value, dtype=float)))


def per_slot_uniform_plugin_error(
    ideal_score: np.ndarray,
    plugin_score: np.ndarray,
    probability: np.ndarray,
    cost: np.ndarray,
    budget: float,
) -> float:
    reward_difference = probability * (ideal_score - plugin_score)
    _, positive = selected_value(reward_difference, cost, budget)
    _, negative = selected_value(-reward_difference, cost, budget)
    return max(positive, negative)


def exact_priced_trajectory_benchmark(
    ideal_score: np.ndarray,
    probability: np.ndarray,
    cost: np.ndarray,
    queue: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve the priced trajectory-conditioned average-budget benchmark."""

    T, K = ideal_score.shape
    cost_trace = np.broadcast_to(np.asarray(cost, dtype=float), (T, K))
    priced_coefficient = (
        probability * ideal_score - (queue[:, None] / cfg.V_dpp) * cost_trace
    )
    objective = -priced_coefficient.reshape(-1)

    variable_indices = np.arange(T * K, dtype=int)
    slot_rows = np.repeat(np.arange(T, dtype=int), K)
    global_rows = np.full(T * K, T, dtype=int)
    rows = np.concatenate((slot_rows, global_rows))
    columns = np.concatenate((variable_indices, variable_indices))
    data = np.concatenate((cost_trace.reshape(-1), cost_trace.reshape(-1)))
    matrix = coo_matrix(
        (data, (rows, columns)), shape=(T + 1, T * K)
    ).tocsr()

    lower = np.full(T + 1, -np.inf, dtype=float)
    upper = np.r_[np.full(T, cfg.slot_budget), cfg.eta * T]
    result = milp(
        c=objective,
        integrality=np.ones(T * K, dtype=np.int8),
        bounds=Bounds(np.zeros(T * K), np.ones(T * K)),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"time_limit": 2400, "mip_rel_gap": 1e-4},
    )
    if not result.success:
        raise RuntimeError(
            f"Trajectory benchmark MILP failed: status={result.status}, "
            f"message={result.message}"
        )

    actions = np.rint(result.x).astype(np.uint8).reshape(T, K)
    action_cost = np.sum(actions * cost_trace, axis=1)
    unpriced_reward = np.sum(actions * probability * ideal_score, axis=1)
    gamma = (queue / cfg.V_dpp) * (action_cost - cfg.eta)
    metrics = {
        "benchmark_priced_reward_scaled": float(
            np.mean(unpriced_reward - gamma)
        ),
    }
    return actions, metrics


def run_seed(
    env: Environment,
    rollout_seed: int,
    noise_sigma: float,
    trace: dict[str, np.ndarray],
    fixed_reference: FixedReference,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    cfg = env.cfg
    cache = trace["x"][0].copy()
    age = np.ones(cfg.K, dtype=int)
    queue = 0.0

    clean_oracle_trace = np.zeros((cfg.T, cfg.K), dtype=float)
    queue_trace = np.zeros(cfg.T, dtype=float)
    noisy_oracle_actions = np.zeros((cfg.T, cfg.K), dtype=np.uint8)

    oracle_reward_scaled_sum = 0.0
    total_risk_scaled_sum = 0.0
    plugin_error_scaled_sum = 0.0
    loss_raw_sum = 0.0

    for t in range(cfg.T):
        fresh = trace["x"][t + 1]
        probability = trace["p"][t]
        analytic_raw = true_ideal_score(env, cache, age)
        analytic_scaled = scale_by_fixed_reference(
            analytic_raw, fixed_reference
        )

        noisy_oracle_scaled = np.clip(
            analytic_scaled
            + noise_sigma * trace["oracle_noise_z"][t],
            0.0,
            SCORE_CAP,
        )
        utility = (
            cfg.V_dpp * probability * noisy_oracle_scaled
            - queue * env.costs
        )
        action = knapsack_selection(utility, env.costs, cfg.slot_budget)
        action_cost = float(np.dot(action, env.costs))
        success = action & (trace["uniform"][t] < probability)
        post_cache = cache.copy()
        post_cache[success] = fresh[success]

        clean_oracle_trace[t] = analytic_scaled
        queue_trace[t] = queue
        noisy_oracle_actions[t] = action.astype(np.uint8)
        oracle_reward_scaled_sum += float(
            np.sum(action * probability * analytic_scaled)
        )
        total_risk_scaled_sum += float(np.sum(analytic_scaled))
        plugin_error_scaled_sum += per_slot_uniform_plugin_error(
            analytic_scaled,
            noisy_oracle_scaled,
            probability,
            env.costs,
            cfg.slot_budget,
        )

        component_loss = float(env.component_energy(fresh, post_cache).sum())
        loss_raw_sum += 0.5 * component_loss

        queue = max(queue + action_cost - cfg.eta, 0.0)
        cache = post_cache
        age += 1
        age[success] = 1

    benchmark_actions, benchmark = exact_priced_trajectory_benchmark(
        clean_oracle_trace,
        trace["p"],
        env.costs,
        queue_trace,
        cfg,
    )

    delta_scaled = plugin_error_scaled_sum / cfg.T
    delta_raw = fixed_reference.scale * delta_scaled
    scheduler_reward_scaled = oracle_reward_scaled_sum / cfg.T
    scheduler_reward_raw = fixed_reference.scale * scheduler_reward_scaled
    total_risk_scaled = total_risk_scaled_sum / cfg.T
    benchmark_priced_scaled = benchmark["benchmark_priced_reward_scaled"]
    benchmark_priced_raw = fixed_reference.scale * benchmark_priced_scaled
    U_star_scaled = total_risk_scaled - benchmark_priced_scaled
    U_star_raw = fixed_reference.scale * U_star_scaled
    B_dpp = 0.5 * max(cfg.eta**2, (cfg.slot_budget - cfg.eta) ** 2)
    B_over_V_raw = fixed_reference.scale * B_dpp / cfg.V_dpp
    theorem2_gap_raw = benchmark_priced_raw - scheduler_reward_raw
    theorem2_rhs_raw = B_over_V_raw + 2.0 * delta_raw
    avg_loss_raw = loss_raw_sum / cfg.T
    loss_minus_half_U_star_raw = avg_loss_raw - 0.5 * U_star_raw
    corollary1_correction_rhs_raw = 0.5 * theorem2_rhs_raw

    row: dict[str, Any] = {
        "version": VERSION,
        "policy": "Noisy-Analytic-Oracle",
        "rollout_seed": rollout_seed,
        "K": cfg.K,
        "T": cfg.T,
        "base_a": base_a,
        "base_b": base_b,
        "base_delta": base_delta,
        "noise_sigma": noise_sigma,
        "noise_domain": "fixed_scaled_analytic_oracle_score",
        "score_scaling": "fixed_reference",
        "eta": cfg.eta,
        "V": cfg.V_dpp,
        "fixed_reference_relevance_mean": fixed_reference.relevance_mean,
        "fixed_reference_variability_mean": fixed_reference.variability_mean,
        "fixed_reference_staleness_mean": fixed_reference.staleness_mean,
        "fixed_reference_scale": fixed_reference.scale,
        "empirical_plugin_error_delta_raw": delta_raw,
        "B_over_V_raw": B_over_V_raw,
        "noisy_oracle_avg_reward_raw": scheduler_reward_raw,
        "benchmark_priced_reward_raw": benchmark_priced_raw,
        "U_star_raw": U_star_raw,
        "theorem2_lhs_gap_raw": theorem2_gap_raw,
        "theorem2_rhs_raw": theorem2_rhs_raw,
        "theorem2_margin_raw": theorem2_rhs_raw - theorem2_gap_raw,
        "theorem2_holds": theorem2_gap_raw <= theorem2_rhs_raw + 1e-12,
        "prediction_loss_avg_raw": avg_loss_raw,
        "loss_minus_half_U_star_raw": loss_minus_half_U_star_raw,
        "corollary1_correction_rhs_raw": corollary1_correction_rhs_raw,
        "corollary1_margin_raw": (
            corollary1_correction_rhs_raw - loss_minus_half_U_star_raw
        ),
        "corollary1_holds": (
            loss_minus_half_U_star_raw
            <= corollary1_correction_rhs_raw + 1e-12
        ),
    }
    return row, benchmark_actions, noisy_oracle_actions


def summarize_seed_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "version": VERSION,
        "policy": rows[0]["policy"],
        "aggregation": "mean_over_rollout_seeds",
        "seed_count": len(rows),
        "noise_domain": rows[0]["noise_domain"],
        "score_scaling": rows[0]["score_scaling"],
    }
    skip = {"version", "rollout_seed", "theorem2_holds", "corollary1_holds"}
    for key, value in rows[0].items():
        if key in skip:
            continue
        if isinstance(value, Real):
            summary[key] = float(np.mean([float(row[key]) for row in rows]))
    summary["theorem2_holds_rate"] = float(
        np.mean([bool(row["theorem2_holds"]) for row in rows])
    )
    summary["corollary1_holds_rate"] = float(
        np.mean([bool(row["corollary1_holds"]) for row in rows])
    )
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", "--output",
        type=Path,
        help="Directory for the measurements and PDFs.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small two-seed validation instead of the full experiment.",
    )
    args = parser.parse_args()

    output_root = args.output_root
    if output_root is None:
        output_root = (
            OUTPUT_ROOT / "smoke"
            if args.smoke
            else OUTPUT_ROOT
        )
    output_root.mkdir(parents=True, exist_ok=True)

    seeds = ROLLOUT_SEEDS
    cfg = replace(
        Config(),
        warmup=0,
        seeds=seeds,
        eta=base_eta,
        V_dpp=base_V,
    )
    if args.smoke:
        smoke_seeds = (0, 1) if seed_mode else (0,)
        cfg = replace(
            cfg,
            K=6,
            T=60,
            seeds=smoke_seeds,
            train_length=600,
            train_burnin=100,
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    env = make_environment(cfg)
    fixed_reference = estimate_fixed_reference(env)
    print(
        "Analytic-oracle fixed-reference noise sweep: "
        f"{len(NOISE_LEVELS)} noise levels, {len(cfg.seeds)} rollout seeds, "
        f"s_ref={fixed_reference.scale:.6g}"
    )

    rows: list[dict[str, Any]] = []
    benchmark_action_sets: list[list[np.ndarray]] = []
    noisy_oracle_action_sets: list[list[np.ndarray]] = []
    traces = {
        rollout_seed: make_trace(env, rollout_seed)
        for rollout_seed in cfg.seeds
    }

    for noise_index, noise_sigma in enumerate(NOISE_LEVELS, start=1):
        print(
            f"[{noise_index}/{len(NOISE_LEVELS)}] noise sigma={noise_sigma:g}",
            flush=True,
        )
        sigma_benchmark_actions: list[np.ndarray] = []
        sigma_noisy_actions: list[np.ndarray] = []
        for seed_index, rollout_seed in enumerate(cfg.seeds, start=1):
            print(
                f"  [{seed_index}/{len(cfg.seeds)}] "
                f"rollout seed={rollout_seed}",
                flush=True,
            )
            row, benchmark_actions, noisy_actions = run_seed(
                env,
                rollout_seed,
                noise_sigma,
                traces[rollout_seed],
                fixed_reference,
            )
            rows.append(row)
            sigma_benchmark_actions.append(benchmark_actions)
            sigma_noisy_actions.append(noisy_actions)
        benchmark_action_sets.append(sigma_benchmark_actions)
        noisy_oracle_action_sets.append(sigma_noisy_actions)

    seed_csv = output_root / (
        "nonlinear_theorem2_corollary1_analytic_oracle_noise_sweep_"
        f"seed_results_{timestamp}.csv"
    )
    write_csv(seed_csv, rows)
    written = [seed_csv]
    if seed_mode:
        mean_csv = output_root / (
            "nonlinear_theorem2_corollary1_analytic_oracle_noise_sweep_"
            f"seed_mean_{timestamp}.csv"
        )
        mean_rows = [
            summarize_seed_rows(
                [
                    row
                    for row in rows
                    if float(row["noise_sigma"]) == float(noise_sigma)
                ]
            )
            for noise_sigma in NOISE_LEVELS
        ]
        write_csv(mean_csv, mean_rows)
        written.append(mean_csv)

    actions_path = output_root / (
        "nonlinear_theorem2_corollary1_analytic_oracle_noise_sweep_"
        f"actions_{timestamp}.npz"
    )
    np.savez_compressed(
        actions_path,
        noise_levels=np.asarray(NOISE_LEVELS, dtype=float),
        rollout_seeds=np.asarray(cfg.seeds, dtype=int),
        Q_clean_analytic_oracle_benchmark=np.asarray(
            benchmark_action_sets, dtype=np.uint8
        ),
        Q_noisy_analytic_oracle=np.asarray(
            noisy_oracle_action_sets, dtype=np.uint8
        ),
        score_scaling="fixed_reference",
        fixed_reference_relevance_mean=np.asarray(
            fixed_reference.relevance_mean
        ),
        fixed_reference_variability_mean=np.asarray(
            fixed_reference.variability_mean
        ),
        fixed_reference_staleness_mean=np.asarray(
            fixed_reference.staleness_mean
        ),
        fixed_reference_scale=np.asarray(fixed_reference.scale),
    )
    written.append(actions_path)
    write_csv(output_root / "per_seed.csv", rows)
    plot_input = output_root / "seed_mean.csv"
    write_csv(plot_input, mean_rows if seed_mode else rows)
    plot_csv(plot_input, output_root, "nonlinear")

    for path in written:
        print(f"Saved: {path.name}")


if __name__ == "__main__":
    main()
