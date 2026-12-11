"""Run FSR-PS-only eta and V sweeps with a learned vector MLP.

The mode switches below select the active sweeps, scaling rule, MLP handling,
and rollout-seed set.  The experiment uses `base_a`, `base_b`, and
`base_delta`.  Metric tables are written as CSV files; when
`mlp_train_mode=True`, the learned MLP parameters are also stored as an NPZ
file in the active scaling directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from common.experiment_environments import NonlinearVectorEnvironment as Environment


# ---------------------------------------------------------------------------
# Experiment switches
# ---------------------------------------------------------------------------
v_mode = True  # True: run the V sweep; False: skip the V sweep.
eta_mode = True  # True: run the eta sweep; False: skip the eta sweep.
fixed_mode = False  # True: fixed scaling; False: per-slot sum normalization.
mlp_train_mode = True  # True: train and save the MLP; False: load it.
seed_mode = True  # True: seeds 0--9 plus a mean CSV; False: seed 0 only.


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path("outputs/budget_control")
VERSION = "vector-fsr-ps-v-eta-sweep-v1"

base_a = 1.5
base_b = 1.5
base_delta = 0.8

BASE_V = 100.0
BASE_ETA = 3.0
ETA_VALUES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
V_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0, 30.0, 50.0, 100.0, 300.0, 500.0, 1000.0)
ROLLOUT_SEEDS = tuple(range(10)) if seed_mode else (0,)


@dataclass(frozen=True)
class Config:
    K: int = 30
    T: int = 5000
    warmup: int = 500
    seeds: tuple[int, ...] = ROLLOUT_SEEDS
    rho: float = math.exp(-0.02)
    tau0: float = 0.75
    kappa: float = 1.25
    nonlinear_mix: float = 0.65
    cost_low: float = 0.30
    cost_high: float = 1.60
    eta: float = BASE_ETA
    slot_budget: float = 10.0
    V_dpp: float = BASE_V
    vhat_momentum: float = 0.80
    train_length: int = 10000
    train_burnin: int = 800
    environment_seed: int = 77

    @property
    def n_eval(self) -> int:
        return self.T - self.warmup


class LearnedVectorPredictor:
    """Finite-sample tanh MLP trained only from nonlinear target observations."""

    MODEL_VERSION = "tanh_residual_mlp_v1"

    def __init__(
        self,
        env: Environment,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        seed: int,
    ) -> None:
        self.env = env
        self.hidden_dim = max(64, 4 * env.cfg.K)
        self.x_mean = np.mean(x_train, axis=0)
        self.x_scale = np.maximum(np.std(x_train, axis=0), 1e-8)
        self.y_mean = np.mean(y_train, axis=0)
        self.y_scale = np.maximum(np.std(y_train, axis=0), 1e-8)
        self._initialize(seed)
        self._fit(x_train, y_train, x_val, y_val, seed)
        self._set_metrics(x_train, y_train, x_val, y_val)

    def _initialize(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        K = self.env.cfg.K
        limit = math.sqrt(6.0 / (K + self.hidden_dim))
        self.w_input = rng.uniform(-limit, limit, size=(K, self.hidden_dim))
        self.b_hidden = np.zeros(self.hidden_dim, dtype=float)
        self.w_output = rng.normal(0.0, 0.03, size=(self.hidden_dim, K))
        self.b_output = np.zeros(K, dtype=float)
        self.w_skip = np.zeros((K, K), dtype=float)

    def _normalize_x(self, x: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(x, dtype=float)) - self.x_mean) / self.x_scale

    def _normalize_y(self, y: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(y, dtype=float)) - self.y_mean) / self.y_scale

    def _forward_normalized(self, x_normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(x_normalized @ self.w_input + self.b_hidden)
        prediction = x_normalized @ self.w_skip + hidden @ self.w_output + self.b_output
        return prediction, hidden

    def _fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        seed: int,
    ) -> None:
        x_normalized = self._normalize_x(x_train)
        y_normalized = self._normalize_y(y_train)
        x_val_normalized = self._normalize_x(x_val)
        y_val_normalized = self._normalize_y(y_val)
        parameters = [self.w_input, self.b_hidden, self.w_output, self.b_output, self.w_skip]
        first_moment = [np.zeros_like(parameter) for parameter in parameters]
        second_moment = [np.zeros_like(parameter) for parameter in parameters]
        rng = np.random.default_rng(seed + 1)
        beta1, beta2, learning_rate, epsilon = 0.9, 0.999, 3e-3, 1e-8
        batch_size = min(256, len(x_normalized))
        best_parameters = [parameter.copy() for parameter in parameters]
        best_validation_loss = float("inf")
        checks_without_improvement = 0

        for step in range(1, 4001):
            batch = rng.integers(len(x_normalized), size=batch_size)
            xb, yb = x_normalized[batch], y_normalized[batch]
            prediction, hidden = self._forward_normalized(xb)
            output_gradient = 2.0 * (prediction - yb) / len(xb)
            hidden_gradient = (output_gradient @ self.w_output.T) * (1.0 - hidden**2)
            gradients = [
                xb.T @ hidden_gradient,
                np.sum(hidden_gradient, axis=0),
                hidden.T @ output_gradient,
                np.sum(output_gradient, axis=0),
                xb.T @ output_gradient,
            ]
            for parameter, gradient, moment1, moment2 in zip(
                parameters, gradients, first_moment, second_moment
            ):
                moment1 *= beta1
                moment1 += (1.0 - beta1) * gradient
                moment2 *= beta2
                moment2 += (1.0 - beta2) * gradient**2
                corrected1 = moment1 / (1.0 - beta1**step)
                corrected2 = moment2 / (1.0 - beta2**step)
                parameter -= learning_rate * corrected1 / (np.sqrt(corrected2) + epsilon)

            if step % 100 == 0:
                validation_prediction, _ = self._forward_normalized(x_val_normalized)
                validation_loss = float(
                    np.mean((validation_prediction - y_val_normalized) ** 2)
                )
                if validation_loss < best_validation_loss - 1e-10:
                    best_validation_loss = validation_loss
                    best_parameters = [parameter.copy() for parameter in parameters]
                    checks_without_improvement = 0
                else:
                    checks_without_improvement += 1
                    if checks_without_improvement >= 12:
                        break

        self.w_input, self.b_hidden, self.w_output, self.b_output, self.w_skip = (
            best_parameters
        )

    def _set_metrics(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        self.train_r2 = self._r2(y_train, self.predict(x_train))
        self.validation_r2 = self._r2(y_val, self.predict(x_val))
        self.lhat2 = np.mean(self.jacobian_energy(x_train), axis=0)
        self.initial_vhat = np.var(x_train, axis=0, ddof=1)

    @staticmethod
    def _signature(env: Environment) -> str:
        cfg = env.cfg
        return json.dumps(
            {
                "version": LearnedVectorPredictor.MODEL_VERSION,
                "K": cfg.K,
                "a": env.a,
                "b": env.b,
                "environment_seed": cfg.environment_seed,
                "train_length": cfg.train_length,
                "train_burnin": cfg.train_burnin,
                "rho": cfg.rho,
                "tau0": cfg.tau0,
                "kappa": cfg.kappa,
                "nonlinear_mix": cfg.nonlinear_mix,
                "hidden_dim": max(64, 4 * cfg.K),
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            signature=self._signature(self.env),
            x_mean=self.x_mean,
            x_scale=self.x_scale,
            y_mean=self.y_mean,
            y_scale=self.y_scale,
            w_input=self.w_input,
            b_hidden=self.b_hidden,
            w_output=self.w_output,
            b_output=self.b_output,
            w_skip=self.w_skip,
        )

    @classmethod
    def load(
        cls,
        path: Path,
        env: Environment,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "LearnedVectorPredictor":
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["signature"].item()) != cls._signature(env):
                raise ValueError("Saved MLP does not match the current base configuration.")
            predictor = cls.__new__(cls)
            predictor.env = env
            for name in (
                "x_mean",
                "x_scale",
                "y_mean",
                "y_scale",
                "w_input",
                "b_hidden",
                "w_output",
                "b_output",
                "w_skip",
            ):
                setattr(predictor, name, np.asarray(archive[name], dtype=float))

        predictor.hidden_dim = predictor.w_input.shape[1]
        K = env.cfg.K
        expected_shapes = {
            "x_mean": (K,),
            "x_scale": (K,),
            "y_mean": (K,),
            "y_scale": (K,),
            "w_input": (K, predictor.hidden_dim),
            "b_hidden": (predictor.hidden_dim,),
            "w_output": (predictor.hidden_dim, K),
            "b_output": (K,),
            "w_skip": (K, K),
        }
        if any(getattr(predictor, name).shape != shape for name, shape in expected_shapes.items()):
            raise ValueError("Saved MLP has invalid parameter shapes.")
        predictor._set_metrics(x_train, y_train, x_val, y_val)
        return predictor

    @staticmethod
    def _r2(y: np.ndarray, prediction: np.ndarray) -> float:
        residual = float(np.sum((y - prediction) ** 2))
        total = float(np.sum((y - np.mean(y, axis=0, keepdims=True)) ** 2))
        return 1.0 - residual / max(total, 1e-12)

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_normalized = self._normalize_x(x)
        prediction, _ = self._forward_normalized(x_normalized)
        result = prediction * self.y_scale + self.y_mean
        return result[0] if np.asarray(x).ndim == 1 else result

    def jacobian_energy(self, x: np.ndarray) -> np.ndarray:
        x_normalized = self._normalize_x(x)
        _, hidden = self._forward_normalized(x_normalized)
        derivative = self.w_skip[None, :, :] + np.einsum(
            "ih,nh,hj->nij", self.w_input, 1.0 - hidden**2, self.w_output
        )
        derivative *= self.y_scale[None, None, :] / self.x_scale[None, :, None]
        return np.sum(derivative**2, axis=2)


def seed_of(*parts: int) -> int:
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def standardize(x: np.ndarray) -> np.ndarray:
    value = np.asarray(x, dtype=float)
    return (value - value.mean()) / value.std(ddof=0)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = np.asarray(x, dtype=float) - np.max(x)
    value = np.exp(shifted)
    return value / value.sum()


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


def ar1(innovation: np.ndarray, tau2: np.ndarray, rho: float) -> np.ndarray:
    innovation = np.asarray(innovation, dtype=float)
    x = np.zeros_like(innovation, dtype=float)
    x[0] = np.sqrt(tau2) * innovation[0]
    scale = np.sqrt(tau2 * (1.0 - rho**2))
    for t in range(len(innovation) - 1):
        x[t + 1] = rho * x[t] + scale * innovation[t + 1]
    return x


def make_trace(env: Environment, rollout_seed: int) -> dict[str, np.ndarray]:
    cfg = env.cfg
    innovation = np.random.default_rng(
        seed_of(cfg.environment_seed, 222, rollout_seed)
    ).normal(size=(cfg.T + 1, cfg.K))
    x = ar1(innovation, env.tau2, cfg.rho)
    if cfg.T % 2 or cfg.warmup % 2 or cfg.n_eval % 2:
        raise ValueError("T, warmup, and evaluation length must be even.")

    rng = np.random.default_rng(seed_of(cfg.environment_seed, 232, rollout_seed))

    def balanced_states(length: int) -> np.ndarray:
        half = np.r_[
            np.full(length // 2, -1, dtype=np.int8),
            np.full(length // 2, 1, dtype=np.int8),
        ]
        return np.column_stack([rng.permutation(half) for _ in range(cfg.K)])

    channel_state = np.vstack(
        (balanced_states(cfg.warmup), balanced_states(cfg.n_eval))
    )
    probability = 0.5 + 0.5 * base_delta * channel_state.astype(float)
    return {
        "x": x,
        "p": probability,
        "uniform": rng.random((cfg.T, cfg.K)),
    }


def prepare_training_data(
    env: Environment,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cfg = env.cfg
    innovation = np.random.default_rng(
        seed_of(cfg.environment_seed, 301, 100, 100)
    ).normal(size=(cfg.train_length, cfg.K))
    x = ar1(innovation, env.tau2, cfg.rho)[cfg.train_burnin :]
    y = env.target(x)
    split = int(0.8 * len(x))
    return x[:split], y[:split], x[split:], y[split:]


def fit_or_load_predictor(env: Environment, model_path: Path) -> LearnedVectorPredictor:
    x_train, y_train, x_val, y_val = prepare_training_data(env)
    if mlp_train_mode:
        predictor = LearnedVectorPredictor(
            env,
            x_train,
            y_train,
            x_val,
            y_val,
            seed_of(env.cfg.environment_seed, 302, 100, 100),
        )
        predictor.save(model_path)
        return predictor

    if not model_path.exists():
        raise FileNotFoundError(
            "mlp_train_mode=False, but the saved MLP does not exist: "
            f"{model_path.name}"
        )
    return LearnedVectorPredictor.load(
        model_path, env, x_train, y_train, x_val, y_val
    )


def stale_factor(env: Environment, age: np.ndarray) -> np.ndarray:
    return 2.0 * (1.0 - np.power(env.cfg.rho, np.asarray(age, dtype=float)))


def estimate_fixed_scale(env: Environment, predictor: LearnedVectorPredictor) -> float:
    """Compute one FSR-PS scale before all sweeps, using the baseline eta=3."""

    request_rate = min(BASE_ETA / (env.cfg.K * float(np.mean(env.costs))), 1.0)
    success_rate = float(np.clip(0.5 * request_rate, 1e-6, 1.0))
    expected_rho_age = (
        success_rate * env.cfg.rho
        / (1.0 - (1.0 - success_rate) * env.cfg.rho)
    )
    expected_staleness = 2.0 * (1.0 - expected_rho_age)
    fixed_scale = (
        float(np.mean(predictor.lhat2))
        * float(np.mean(predictor.initial_vhat))
        * expected_staleness
    )
    if not np.isfinite(fixed_scale) or fixed_scale <= 0.0:
        raise ValueError(f"Invalid FSR-PS fixed scale: {fixed_scale}")
    return fixed_scale


def scale_fsr_score(raw_score: np.ndarray, fixed_scale: float) -> np.ndarray:
    value = np.maximum(np.asarray(raw_score, dtype=float), 0.0)
    if fixed_mode:
        return value / fixed_scale
    total = float(value.sum())
    return value / total if total > 1e-15 else value


def knapsack_selection(
    value: np.ndarray,
    cost: np.ndarray,
    budget: float,
    scale: int = 100,
) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    cost = np.asarray(cost, dtype=float)
    K = len(value)
    weight = np.rint(cost * scale).astype(int)
    capacity = int(np.rint(budget * scale))
    action = np.zeros(K, dtype=bool)
    if capacity <= 0 or K == 0:
        return action

    dp = np.zeros(capacity + 1, dtype=float)
    keep = np.zeros((K, capacity + 1), dtype=bool)
    for k in range(K):
        item_value = float(value[k])
        item_weight = int(weight[k])
        if item_value <= 0.0 or item_weight > capacity:
            continue
        candidate = dp[:-item_weight] + item_value
        better = candidate > dp[item_weight:]
        if np.any(better):
            next_dp = dp.copy()
            indices = np.where(better)[0] + item_weight
            next_dp[indices] = candidate[better]
            keep[k, indices] = True
            dp = next_dp

    remaining = capacity
    for k in range(K - 1, -1, -1):
        if keep[k, remaining]:
            action[k] = True
            remaining -= weight[k]
    return action


def update_variance(
    env: Environment,
    vhat: np.ndarray,
    fresh: np.ndarray,
    cache: np.ndarray,
    age: np.ndarray,
    success: np.ndarray,
) -> None:
    factor = stale_factor(env, age)
    for k in np.flatnonzero(success):
        observed = (float(fresh[k]) - float(cache[k])) ** 2 / max(
            float(factor[k]), 1e-12
        )
        vhat[k] = (
            env.cfg.vhat_momentum * vhat[k]
            + (1.0 - env.cfg.vhat_momentum) * observed
        )


def fsr_ps_rollout(
    env: Environment,
    predictor: LearnedVectorPredictor,
    trace: dict[str, np.ndarray],
    rollout_seed: int,
    fixed_scale: float,
) -> dict[str, Any]:
    cfg = env.cfg
    cache = trace["x"][0].copy()
    age = np.ones(cfg.K, dtype=int)
    vhat = predictor.initial_vhat.copy()
    queue = 0.0

    discrepancy_sum = 0.0
    output_energy_sum = 0.0
    cost_sum = 0.0
    aoi_sum = 0.0
    aoi_squared_sum = 0.0
    aoi_count = 0
    max_aoi = -float("inf")
    min_aoi = float("inf")
    queue_sum = 0.0
    max_queue = -float("inf")
    min_queue = float("inf")

    for t in range(cfg.T):
        fresh = trace["x"][t + 1]
        probability = trace["p"][t]
        raw_score = predictor.lhat2 * vhat * stale_factor(env, age)
        scaled_score = scale_fsr_score(raw_score, fixed_scale)
        utility = cfg.V_dpp * probability * scaled_score - queue * env.costs
        action = knapsack_selection(utility, env.costs, cfg.slot_budget)
        cost = float(np.dot(action, env.costs))
        success = action & (trace["uniform"][t] < probability)
        post_cache = cache.copy()
        post_cache[success] = fresh[success]

        update_variance(env, vhat, fresh, cache, age, success)
        if t >= cfg.warmup:
            discrepancy_sum += float(env.component_energy(fresh, post_cache).sum())
            output_energy_sum += env.output_energy(fresh)
            cost_sum += cost

            aoi_float = age.astype(float)
            aoi_sum += float(aoi_float.sum())
            aoi_squared_sum += float(np.square(aoi_float).sum())
            aoi_count += cfg.K
            max_aoi = max(max_aoi, float(aoi_float.max()))
            min_aoi = min(min_aoi, float(aoi_float.min()))

            queue_sum += queue
            max_queue = max(max_queue, queue)
            min_queue = min(min_queue, queue)

        queue = max(queue + cost - cfg.eta, 0.0)
        cache = post_cache
        age += 1
        age[success] = 1

    avg_aoi = aoi_sum / aoi_count
    aoi_variance = max(aoi_squared_sum / aoi_count - avg_aoi**2, 0.0)
    # max/min cover the evaluation queue states through the terminal Q(T+1).
    max_queue = max(max_queue, queue)
    min_queue = min(min_queue, queue)
    return {
        "version": VERSION,
        "scaling_mode": "fixed" if fixed_mode else "sum",
        "V": cfg.V_dpp,
        "eta": cfg.eta,
        "rollout_seed": rollout_seed,
        "base_a": base_a,
        "base_b": base_b,
        "base_delta": base_delta,
        "discrepancy_percent": 100.0
        * discrepancy_sum
        / max(output_energy_sum, 1e-12),
        "avg_cost": cost_sum / cfg.n_eval,
        "avg_aoi": avg_aoi,
        "aoi_std": math.sqrt(aoi_variance),
        "max_aoi": max_aoi,
        "min_aoi": min_aoi,
        "avg_queue": queue_sum / cfg.n_eval,
        "queue_t_plus_1": queue,
        "max_queue": max_queue,
        "min_queue": min_queue,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_seed_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for row in rows:
        key = (float(row["V"]), float(row["eta"]))
        groups.setdefault(key, []).append(row)

    metric_names = (
        "discrepancy_percent",
        "avg_cost",
        "avg_aoi",
        "aoi_std",
        "max_aoi",
        "min_aoi",
        "avg_queue",
        "queue_t_plus_1",
        "max_queue",
        "min_queue",
    )
    summary: list[dict[str, Any]] = []
    for (v_value, eta_value), group in sorted(groups.items()):
        item: dict[str, Any] = {
            "version": VERSION,
            "scaling_mode": "fixed" if fixed_mode else "sum",
            "V": v_value,
            "eta": eta_value,
            "seed_count": len(group),
            "base_a": base_a,
            "base_b": base_b,
            "base_delta": base_delta,
        }
        item.update(
            {
                metric: float(np.mean([float(row[metric]) for row in group]))
                for metric in metric_names
            }
        )
        summary.append(item)
    return summary


def run_sweep(
    sweep_name: str,
    values: tuple[float, ...],
    base_cfg: Config,
    predictor: LearnedVectorPredictor,
    fixed_scale: float,
    scaling_dir: Path,
    timestamp: str,
) -> list[Path]:
    rows: list[dict[str, Any]] = []
    for value in values:
        if sweep_name == "eta":
            cfg = replace(base_cfg, eta=value, V_dpp=BASE_V)
        elif sweep_name == "v":
            cfg = replace(base_cfg, eta=BASE_ETA, V_dpp=value)
        else:
            raise ValueError(sweep_name)

        env = make_environment(cfg)
        seed_text = ",".join(str(seed) for seed in cfg.seeds)
        print(f"{sweep_name}={value:g}: seeds {seed_text}")
        for rollout_seed in cfg.seeds:
            trace = make_trace(env, rollout_seed)
            rows.append(
                fsr_ps_rollout(env, predictor, trace, rollout_seed, fixed_scale)
            )

    output_dir = scaling_dir / f"{sweep_name}_sweep"
    seed_output = output_dir / (
        f"fsr_ps_{sweep_name}_sweep_seed_results_{timestamp}.csv"
    )
    write_csv(seed_output, rows)
    written = [seed_output]
    if seed_mode:
        mean_output = output_dir / (
            f"fsr_ps_{sweep_name}_sweep_seed_mean_{timestamp}.csv"
        )
        write_csv(mean_output, summarize_seed_rows(rows))
        written.append(mean_output)
    return written


METRICS = ("discrepancy_percent", "avg_cost", "avg_queue", "terminal_queue_over_T")


def render(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, parameter, label in (("v_sweep", "V", "$V$"), ("eta_sweep", "eta", r"$\eta$")):
        if (name == "v_sweep" and not v_mode) or (name == "eta_sweep" and not eta_mode):
            continue
        with (output / f"{name}.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        values = [[f"{float(row[parameter]):g}"] + [f"{float(row[m]):.4f}" for m in METRICS] for row in rows]
        labels = [label, "Disc. (%)", "Cost", "Queue", r"$Z_{T+1}/T$"]
        with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                             "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42}):
            fig, ax = plt.subplots(figsize=(4.0, 0.20 * (len(rows) + 1)))
            ax.axis("off")
            table = ax.table(cellText=values, colLabels=labels, loc="center",
                             cellLoc="center", edges="open")
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            for (i, _), cell in table.get_celld().items():
                if i == 0:
                    cell.visible_edges = "BT"
                    cell.set_text_props(weight="bold")
                elif i == len(rows):
                    cell.visible_edges = "B"
                cell.set_linewidth(0.5)
            fig.savefig(output / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", "--output",
        type=Path,
        help="Destination directory (default: outputs/budget_control).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small validation experiment instead of the full sweep.",
    )
    parser.add_argument("--plot-only", action="store_true", help="Render saved budget CSVs.")
    args = parser.parse_args()

    if not v_mode and not eta_mode:
        raise ValueError("At least one of v_mode or eta_mode must be True.")

    output_root = args.output_root
    if output_root is None:
        output_root = OUTPUT_ROOT / "smoke" if args.smoke else OUTPUT_ROOT

    if args.plot_only:
        render(output_root)
        return

    # Create separate fixed- and sum-scaling output directories.
    (output_root / "fixed").mkdir(parents=True, exist_ok=True)
    (output_root / "sum").mkdir(parents=True, exist_ok=True)

    base_cfg = Config()
    eta_values = ETA_VALUES
    v_values = V_VALUES
    if args.smoke:
        base_cfg = replace(
            base_cfg,
            K=6,
            T=80,
            warmup=20,
            seeds=ROLLOUT_SEEDS,
            train_length=600,
            train_burnin=100,
        )
        eta_values = (1.0, 3.0)
        v_values = (0.1, 100.0)

    scaling_dir = output_root / ("fixed" if fixed_mode else "sum")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    model_path = scaling_dir / "fsr_ps_mlp.npz"
    training_env = make_environment(base_cfg)
    predictor = fit_or_load_predictor(training_env, model_path)
    fixed_scale = estimate_fixed_scale(training_env, predictor)
    print(
        f"MLP train R2={predictor.train_r2:.6f}, "
        f"validation R2={predictor.validation_r2:.6f}, fixed scale={fixed_scale:.8g}"
    )

    written: list[Path] = []
    if eta_mode:
        written.extend(
            run_sweep(
                "eta",
                eta_values,
                base_cfg,
                predictor,
                fixed_scale,
                scaling_dir,
                timestamp,
            )
        )
    if v_mode:
        written.extend(
            run_sweep(
                "v",
                v_values,
                base_cfg,
                predictor,
                fixed_scale,
                scaling_dir,
                timestamp,
            )
        )

    # Export the measured rows from the active sweep, without rerunning the policy.
    selected = "_seed_mean_" if seed_mode else "_seed_results_"
    for path in written:
        print(f"Saved: {path.name}")
        if selected in path.name:
            with path.open(encoding="utf-8", newline="") as handle:
                measured = list(csv.DictReader(handle))
            for row in measured:
                row["terminal_queue_over_T"] = float(row["queue_t_plus_1"]) / base_cfg.T
            write_csv(output_root / f"{path.parent.name}.csv", measured)
    render(output_root)


if __name__ == "__main__":
    main()
