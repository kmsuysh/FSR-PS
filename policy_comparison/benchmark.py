"""Separable vector-output nonlinear mechanism benchmark.

The three sweeps vary sensitivity, temporal variability, and channel
heterogeneity. The eleven policies share a vector-valued nonlinear target
with an orthogonal mixing matrix. Squared discrepancy is additive across
features, so Oracle-PS can evaluate conditional risk before seeing fresh inputs.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, t as student_t

from common.experiment_environments import NonlinearVectorEnvironment as Environment
from common.plot_style import require_times_new_roman
from common.tables import save_table_pdf


VERSION = "nonlinear-mechanism-supplementary-v1"
base_a = 1.5
base_b = 1.5
base_delta = 0.8
random_m = 3
rr_m = 3
max_age_m = 3
max_age_cost_m = 4
long_term_average = 3.0
V = 100.0


POLICIES = (
    "Random", "RR", "Max-Age", "Max-Age/Cost", "Sens-PS", "Var-PS",
    "Age-PS", "Whittle", "LinUCB", "FSR-PS", "Oracle-PS",
)
SWEEP_PLOT_POLICIES = POLICIES
DPP_POLICIES = frozenset(
    ("Sens-PS", "Var-PS", "Age-PS", "Whittle", "LinUCB", "FSR-PS", "Oracle-PS")
)
MARKERS = {
    "Random": "o",
    "RR": "s",
    "Max-Age": "^",
    "Max-Age/Cost": "v",
    "Sens-PS": "v",
    "Var-PS": "P",
    "Age-PS": "D",
    "Whittle": "X",
    "LinUCB": "*",
    "FSR-PS": "^",
    "Oracle-PS": "h",
}
PAPER_COLORS = {
    "Random": "#555555",       # charcoal
    "RR": "#8A5A44",           # brown
    "Max-Age": "#C9A000",      # deep gold
    "Max-Age/Cost": "#001F5B", # deep navy
    "Sens-PS": "#E69F00",      # orange
    "Var-PS": "#8E5FBF",       # purple
    "Age-PS": "#C62828",       # red
    "Whittle": "#20639B",      # blue
    "LinUCB": "#2AA7C9",       # cyan
    "FSR-PS": "#2B8C45",       # green
    "Oracle-PS": "#CC79A7",    # pink
}
DESCRIPTIONS = {
    "Random": "uniform fixed-cardinality selection",
    "RR": "cyclic fixed-cardinality selection",
    "Max-Age": "AoI fixed-cardinality baseline",
    "Max-Age/Cost": "AoI/cost fixed-cardinality baseline",
    "Sens-PS": "learned static sensitivity only",
    "Var-PS": "online variability only",
    "Age-PS": "AoI with the common DPP controller",
    "Whittle": "Whittle AoI index with the common DPP controller",
    "LinUCB": "contextual LinUCB using learned feature-state contexts",
    "FSR-PS": "learned sensitivity x online variance x stale factor",
    "Oracle-PS": "true analytic conditional stale-risk score",
}
GH_NODE, GH_WEIGHT = np.polynomial.hermite.hermgauss(9)
GH_NODE = math.sqrt(2.0) * GH_NODE
GH_WEIGHT = GH_WEIGHT / math.sqrt(math.pi)


@dataclass(frozen=True)
class Config:
    K: int = 30
    T: int = 5000
    warmup: int = 500
    seeds: tuple[int, ...] = tuple(range(10))
    sensitivity_values: tuple[float, ...] = tuple(round(0.2 * i, 1) for i in range(11))
    variability_values: tuple[float, ...] = tuple(round(0.2 * i, 1) for i in range(11))
    channel_values: tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(11))
    a_balanced: float = 0.4
    b_balanced: float = 0.5
    a_for_variability: float = 0.0
    delta_balanced: float = 0.6
    rho: float = math.exp(-0.02)
    tau0: float = 0.75
    kappa: float = 1.25
    nonlinear_mix: float = 0.65
    cost_low: float = 0.30
    cost_high: float = 1.60
    eta: float = long_term_average
    slot_budget: float = 10.0
    V_dpp: float = V
    vhat_momentum: float = 0.96
    linucb_alpha: float = 3.0
    linucb_ridge: float = 1.0
    train_length: int = 10000
    train_burnin: int = 800
    environment_seed: int = 14829
    feature_trace_tag: int = 1324
    channel_trace_tag: int = 202

    @property
    def n_eval(self) -> int:
        return self.T - self.warmup


class LearnedVectorPredictor:
    """Finite-sample tanh MLP surrogate trained only from target observations."""

    MODEL_VERSION = "tanh_residual_mlp_v1"

    def __init__(
        self, env: Environment, x_train: np.ndarray, y_train: np.ndarray,
        x_val: np.ndarray, y_val: np.ndarray, seed: int,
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
        return x_normalized @ self.w_skip + hidden @ self.w_output + self.b_output, hidden

    def _fit(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, seed: int) -> None:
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
            hidden_gradient = (output_gradient @ self.w_output.T) * (1.0 - hidden ** 2)
            gradients = [
                xb.T @ hidden_gradient,
                np.sum(hidden_gradient, axis=0),
                hidden.T @ output_gradient,
                np.sum(output_gradient, axis=0),
                xb.T @ output_gradient,
            ]
            for parameter, gradient, moment1, moment2 in zip(parameters, gradients, first_moment, second_moment):
                moment1 *= beta1
                moment1 += (1.0 - beta1) * gradient
                moment2 *= beta2
                moment2 += (1.0 - beta2) * gradient ** 2
                corrected1 = moment1 / (1.0 - beta1 ** step)
                corrected2 = moment2 / (1.0 - beta2 ** step)
                parameter -= learning_rate * corrected1 / (np.sqrt(corrected2) + epsilon)

            if step % 100 == 0:
                validation_prediction, _ = self._forward_normalized(x_val_normalized)
                validation_loss = float(np.mean((validation_prediction - y_val_normalized) ** 2))
                if validation_loss < best_validation_loss - 1e-10:
                    best_validation_loss = validation_loss
                    best_parameters = [parameter.copy() for parameter in parameters]
                    checks_without_improvement = 0
                else:
                    checks_without_improvement += 1
                    if checks_without_improvement >= 12:
                        break

        self.w_input, self.b_hidden, self.w_output, self.b_output, self.w_skip = best_parameters

    def _set_metrics(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> None:
        pred_train = self.predict(x_train)
        pred_val = self.predict(x_val)
        self.train_r2 = self._r2(y_train, pred_train)
        self.validation_r2 = self._r2(y_val, pred_val)
        self.validation_spearman = self._spearman(y_val, pred_val)
        self.lhat2 = np.mean(self.jacobian_energy(x_train), axis=0)
        self.initial_vhat = np.var(x_train, axis=0, ddof=1)

    @staticmethod
    def _signature(env: Environment) -> str:
        cfg = env.cfg
        return json.dumps({
            "version": LearnedVectorPredictor.MODEL_VERSION,
            "K": cfg.K,
            "a": env.a,
            "environment_seed": cfg.environment_seed,
            "train_length": cfg.train_length,
            "train_burnin": cfg.train_burnin,
            "rho": cfg.rho,
            "tau0": cfg.tau0,
            "kappa": cfg.kappa,
            "nonlinear_mix": cfg.nonlinear_mix,
            "hidden_dim": max(64, 4 * cfg.K),
        }, sort_keys=True, separators=(",", ":"))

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
        cls, path: Path, env: Environment, x_train: np.ndarray, y_train: np.ndarray,
        x_val: np.ndarray, y_val: np.ndarray,
    ) -> LearnedVectorPredictor:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["signature"].item()) != cls._signature(env):
                raise ValueError("Saved predictor does not match this environment.")
            predictor = cls.__new__(cls)
            predictor.env = env
            predictor.x_mean = np.asarray(archive["x_mean"], dtype=float)
            predictor.x_scale = np.asarray(archive["x_scale"], dtype=float)
            predictor.y_mean = np.asarray(archive["y_mean"], dtype=float)
            predictor.y_scale = np.asarray(archive["y_scale"], dtype=float)
            predictor.w_input = np.asarray(archive["w_input"], dtype=float)
            predictor.b_hidden = np.asarray(archive["b_hidden"], dtype=float)
            predictor.w_output = np.asarray(archive["w_output"], dtype=float)
            predictor.b_output = np.asarray(archive["b_output"], dtype=float)
            predictor.w_skip = np.asarray(archive["w_skip"], dtype=float)
        predictor.hidden_dim = predictor.w_input.shape[1]
        K = env.cfg.K
        if (
            predictor.x_mean.shape != (K,) or predictor.x_scale.shape != (K,)
            or predictor.y_mean.shape != (K,) or predictor.y_scale.shape != (K,)
            or predictor.w_input.shape != (K, predictor.hidden_dim)
            or predictor.b_hidden.shape != (predictor.hidden_dim,)
            or predictor.w_output.shape != (predictor.hidden_dim, K)
            or predictor.b_output.shape != (K,) or predictor.w_skip.shape != (K, K)
        ):
            raise ValueError("Saved predictor has invalid parameter shapes.")
        predictor._set_metrics(x_train, y_train, x_val, y_val)
        return predictor

    @staticmethod
    def _r2(y: np.ndarray, pred: np.ndarray) -> float:
        residual = float(np.sum((y - pred) ** 2))
        total = float(np.sum((y - np.mean(y, axis=0, keepdims=True)) ** 2))
        return 1.0 - residual / max(total, 1e-12)

    @staticmethod
    def _spearman(y: np.ndarray, pred: np.ndarray) -> float:
        value = float(spearmanr(np.ravel(y), np.ravel(pred))[0])
        return value if np.isfinite(value) else 0.0

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_normalized = self._normalize_x(x)
        prediction, _ = self._forward_normalized(x_normalized)
        result = prediction * self.y_scale + self.y_mean
        return result[0] if np.asarray(x).ndim == 1 else result

    def jacobian_energy(self, x: np.ndarray) -> np.ndarray:
        x_normalized = self._normalize_x(x)
        _, hidden = self._forward_normalized(x_normalized)
        derivative = self.w_skip[None, :, :] + np.einsum(
            "ih,nh,hj->nij", self.w_input, 1.0 - hidden ** 2, self.w_output,
        )
        derivative *= self.y_scale[None, None, :] / self.x_scale[None, :, None]
        return np.sum(derivative ** 2, axis=2)


class LinUCB:
    def __init__(self, alpha: float, ridge: float) -> None:
        self.alpha = float(alpha)
        self.inverse = np.eye(7, dtype=float) / float(ridge)
        self.b = np.zeros(7, dtype=float)

    @staticmethod
    def contexts(s: np.ndarray, v: np.ndarray, age: np.ndarray) -> np.ndarray:
        return np.column_stack((np.ones(len(s)), s, v, age, s * v, v * age, s * v * age))

    def score(self, s: np.ndarray, v: np.ndarray, age: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.contexts(s, v, age)
        theta = self.inverse @ self.b
        mean = x @ theta
        bonus = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", x, self.inverse, x), 0.0))
        return np.maximum(mean + self.alpha * bonus, 0.0), x

    def update(self, contexts: np.ndarray, success: np.ndarray, reward: np.ndarray) -> None:
        for k in np.flatnonzero(success):
            x = contexts[k]
            ix = self.inverse @ x
            self.inverse -= np.outer(ix, ix) / max(1.0 + float(x @ ix), 1e-12)
            self.b += x * max(float(reward[k]), 0.0)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path.name}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def seed_of(*parts: int) -> int:
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def standardize(x: np.ndarray) -> np.ndarray:
    value = np.asarray(x, dtype=float)
    return (value - value.mean()) / value.std(ddof=0)


def softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=float) - np.max(x)
    result = np.exp(z)
    return result / result.sum()


def make_environment(cfg: Config, a: float, b: float) -> Environment:
    rng = np.random.default_rng(cfg.environment_seed)
    h = standardize(rng.normal(size=cfg.K))
    r0 = rng.normal(size=cfg.K)
    candidate, correlation = r0.copy(), float("inf")
    for _ in range(2000):
        proposed = rng.permutation(r0)
        value = abs(float(np.corrcoef(h, proposed)[0, 1]))
        if value < correlation:
            candidate, correlation = proposed.copy(), value
    r = standardize(candidate)
    costs = np.round(rng.uniform(cfg.cost_low, cfg.cost_high, size=cfg.K), 2)
    matrix, _ = np.linalg.qr(rng.normal(size=(cfg.K, cfg.K)))
    theta = softmax(a * h)
    tau2 = cfg.tau0 ** 2 * np.exp(b * r) / np.mean(np.exp(b * r))
    return Environment(
        cfg, a, b,
        theta, tau2,
        h, r,
        costs, matrix,
    )

def ar1(innovation: np.ndarray, tau2: np.ndarray, rho: float) -> np.ndarray:
    innovation = np.asarray(innovation, dtype=float)
    x = np.zeros_like(innovation)
    x[0] = np.sqrt(tau2) * innovation[0]
    scale = np.sqrt(tau2 * (1.0 - rho ** 2))
    for t in range(len(innovation) - 1):
        x[t + 1] = rho * x[t] + scale * innovation[t + 1]
    return x


def make_trace(env: Environment, seed: int, delta: float) -> dict[str, np.ndarray]:
    cfg = env.cfg
    innovation = np.random.default_rng(
        seed_of(cfg.environment_seed, cfg.feature_trace_tag, seed)
    ).normal(size=(cfg.T + 1, cfg.K))
    x = ar1(innovation, env.tau2, cfg.rho)
    if cfg.T % 2:
        raise ValueError("T must be even for balanced channel states.")
    rng = np.random.default_rng(seed_of(cfg.environment_seed, cfg.channel_trace_tag, seed))
    if float(delta) == 0.0:
        half = np.r_[np.full(cfg.T // 2, -1, dtype=np.int8), np.full(cfg.T // 2, 1, dtype=np.int8)]
        z = np.column_stack([rng.permutation(half) for _ in range(cfg.K)])
    else:
        if cfg.warmup % 2 or cfg.n_eval % 2:
            raise ValueError("warmup and evaluation lengths must both be even for fixed evaluation-window channel means.")

        def balanced_states(length: int) -> np.ndarray:
            half = np.r_[np.full(length // 2, -1, dtype=np.int8), np.full(length // 2, 1, dtype=np.int8)]
            return np.column_stack([rng.permutation(half) for _ in range(cfg.K)])

        z = np.vstack((balanced_states(cfg.warmup), balanced_states(cfg.n_eval)))
    p = 0.5 + 0.5 * float(delta) * z.astype(float)
    return {"x": x, "p": p, "z": z, "uniform": rng.random((cfg.T, cfg.K))}


def fit_predictor(
    env: Environment, model_path: Path | None = None, force_retrain: bool = False,
) -> LearnedVectorPredictor:
    cfg = env.cfg
    innovation = np.random.default_rng(seed_of(cfg.environment_seed, 301, 100, 100)).normal(size=(cfg.train_length, cfg.K))
    x = ar1(innovation, env.tau2, cfg.rho)[cfg.train_burnin:]
    y = env.target(x)
    split = int(0.8 * len(x))
    x_train, y_train, x_val, y_val = x[:split], y[:split], x[split:], y[split:]
    if not force_retrain and model_path is not None and model_path.exists():
        try:
            return LearnedVectorPredictor.load(model_path, env, x_train, y_train, x_val, y_val)
        except (KeyError, OSError, ValueError):
            pass
    predictor = LearnedVectorPredictor(
        env, x_train, y_train, x_val, y_val,
        seed_of(cfg.environment_seed, 302, 100, 100),
    )
    if model_path is not None:
        predictor.save(model_path)
    return predictor


def stale_factor(env: Environment, age: np.ndarray) -> np.ndarray:
    return 2.0 * (1.0 - np.power(env.cfg.rho, np.asarray(age, dtype=float)))


def oracle_score(env: Environment, cache: np.ndarray, age: np.ndarray) -> np.ndarray:
    rho_age = np.power(env.cfg.rho, np.asarray(age, dtype=float))
    mean = rho_age * cache
    variance = env.tau2 * np.maximum(1.0 - rho_age ** 2, 0.0)
    sample = mean[None, :] + np.sqrt(variance)[None, :] * GH_NODE[:, None]
    delta = env.phi(sample) - env.phi(cache)[None, :]
    return env.theta ** 2 * np.sum(GH_WEIGHT[:, None] * delta ** 2, axis=0)


def normalize(value: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(value, dtype=float), 0.0)
    total = float(x.sum())
    return x / total if total > 1e-15 else x


def top_m(value: np.ndarray, m: int) -> np.ndarray:
    if not 0 <= int(m) <= len(value):
        raise ValueError(f"m must be between 0 and {len(value)}, got {m}.")
    order = np.lexsort((np.arange(len(value)), -np.asarray(value, dtype=float)))
    action = np.zeros(len(value), dtype=bool)
    action[order[:int(m)]] = True
    return action

def select_dpp(
    env: Environment,
    utility: np.ndarray,
) -> np.ndarray:
    """Exact 0-1 knapsack under the instantaneous slot budget."""

    action, _ = knapsack_selection(
        value=utility,
        cost=env.costs,
        budget=env.cfg.slot_budget,
        scale=100,
    )

    return action.astype(bool)

def knapsack_selection(
    value: np.ndarray,
    cost: np.ndarray,
    budget: float,
    scale: int = 100,
) -> tuple[np.ndarray, float]:
    value = np.asarray(value, dtype=float)
    cost = np.asarray(cost, dtype=float)

    K = len(value)
    weight = np.rint(cost * scale).astype(int)
    capacity = int(np.rint(budget * scale))

    q = np.zeros(K, dtype=int)

    if capacity <= 0 or K == 0:
        return q, 0.0

    dp = np.zeros(capacity + 1, dtype=float)
    keep = np.zeros((K, capacity + 1), dtype=bool)

    for k in range(K):
        v = float(value[k])
        w = int(weight[k])

        # Non-positive utility is never beneficial.
        if v <= 0.0 or w > capacity:
            continue

        if w <= 0:
            q[k] = 1
            dp += v
            continue

        # Apply the 0-1 knapsack dynamic-programming recurrence.
        candidate = dp[:-w] + v
        better = candidate > dp[w:]

        if np.any(better):
            next_dp = dp.copy()

            idx = np.where(better)[0] + w
            next_dp[idx] = candidate[better]
            keep[k, idx] = True

            dp = next_dp

    # Backtracking
    b = capacity

    for k in range(K - 1, -1, -1):
        if keep[k, b]:
            q[k] = 1
            b -= weight[k]

    return q, float(dp[capacity])


def score(
    policy: str, env: Environment, cache: np.ndarray, age: np.ndarray, predictor: LearnedVectorPredictor,
    vhat: np.ndarray, linucb: LinUCB | None, t: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    if policy == "Oracle-PS":
        return oracle_score(env, cache, age), None
    if policy == "FSR-PS":
        return predictor.lhat2 * vhat * stale_factor(env, age), None
    if policy == "Sens-PS":
        return predictor.lhat2.copy(), None
    if policy == "Var-PS":
        return vhat.copy(), None
    if policy == "Age-PS":
        # Match scalar double-precision powers on CPUs with and without AVX-512.
        # A one-ULP change can break ties between equally ranked knapsack actions.
        return 2.0 * (1.0 - np.float_power(env.cfg.rho, age)), None
    if policy == "Max-Age":
        return age.astype(float), None
    if policy == "Max-Age/Cost":
        return age.astype(float) / env.costs, None
    if policy == "Whittle":
        h = age.astype(float)
        return h * (0.5 * h + 1.5), None
    if policy == "Random":
        return rng.random(env.cfg.K), None
    if policy == "RR":
        cyclic = (np.arange(env.cfg.K) - rr_m * t) % env.cfg.K
        return (env.cfg.K - cyclic).astype(float), None
    if policy == "LinUCB":
        if linucb is None:
            raise ValueError("LinUCB state missing.")
        
        learned, contexts = linucb.score(normalize(predictor.lhat2), normalize(vhat), normalize(stale_factor(env, age)))
        return learned, contexts
    raise ValueError(policy)


def choose(policy: str, raw: np.ndarray, p: np.ndarray, queue: float, env: Environment) -> np.ndarray:
    fixed_m = {
        "Random": random_m,
        "RR": rr_m,
        "Max-Age": max_age_m,
        "Max-Age/Cost": max_age_cost_m,
    }
    if policy in fixed_m:
        return top_m(raw, fixed_m[policy])
    utility = env.cfg.V_dpp * p * normalize(raw) - queue * env.costs
    return select_dpp(env, utility)


def update_variance(env: Environment, vhat: np.ndarray, fresh: np.ndarray, cache: np.ndarray, age: np.ndarray, success: np.ndarray) -> None:
    factor = stale_factor(env, age)
    for k in np.flatnonzero(success):
        observed = (float(fresh[k]) - float(cache[k])) ** 2 / max(float(factor[k]), 1e-12)
        vhat[k] = env.cfg.vhat_momentum * vhat[k] + (1.0 - env.cfg.vhat_momentum) * observed

def predictor_update_reward(
    predictor: LearnedVectorPredictor,
    fresh: np.ndarray,
    cache: np.ndarray,
    success: np.ndarray,
) -> np.ndarray:
    reward = np.zeros(len(cache), dtype=float)
    base_prediction = predictor.predict(cache)

    for k in np.flatnonzero(success):
        updated = cache.copy()
        updated[k] = fresh[k]
        updated_prediction = predictor.predict(updated)
        reward[k] = float(
            np.sum(
                (updated_prediction - base_prediction) ** 2
            )
        )
    return reward


def policy_rollout(
    policy: str, env: Environment, predictor: LearnedVectorPredictor,
    trace: dict[str, np.ndarray], seed: int, record_aoi: bool = False,
) -> dict[str, Any]:
    cfg = env.cfg
    cache = trace["x"][0].copy()
    age = np.ones(cfg.K, dtype=int)
    vhat = predictor.initial_vhat.copy()
    queue = 0.0
    linucb = (
        LinUCB(cfg.linucb_alpha, cfg.linucb_ridge)
        if policy == "LinUCB"
        else None
    )
    rng = np.random.default_rng(
        seed_of(cfg.environment_seed, seed, 701, POLICIES.index(policy))
    )
    actions = np.zeros((cfg.T, cfg.K), dtype=np.uint8)
    aoi_sum = np.zeros(cfg.K, dtype=float)
    total = {key: 0.0 for key in ("disc", "scale", "cost", "queue", "selected", "success", "p", "good", "top_s", "top_v")}
    top_s = set(np.argsort(env.theta ** 2)[-3:])
    top_v = set(np.argsort(env.tau2)[-3:])
    for t in range(cfg.T):
        fresh, p = trace["x"][t + 1], trace["p"][t]
        raw, contexts = score(policy, env, cache, age, predictor, vhat, linucb, t, rng)
        action = choose(policy, raw, p, queue, env)
        actions[t] = action
        cost = float(np.dot(action, env.costs))
        success = action & (trace["uniform"][t] < p)
        post = cache.copy()
        post[success] = fresh[success]
        if linucb is not None:
            learned_energy = predictor_update_reward(
                predictor,
                fresh,
                cache,
                success,
            )

            linucb.update(
                contexts,
                success,
                learned_energy,
            )
        update_variance(env, vhat, fresh, cache, age, success)
        if t >= cfg.warmup:
            if record_aoi:
                aoi_sum += age
            total["disc"] += float(env.component_energy(fresh, post).sum())
            total["scale"] += env.output_energy(fresh)
            total["cost"] += cost
            total["queue"] += queue
            total["selected"] += float(action.sum())
            total["success"] += float(success.sum())
            total["p"] += float(p[action].sum())
            total["good"] += float(np.sum(action & (p > 0.5)))
            total["top_s"] += float(sum(int(k) in top_s for k in np.flatnonzero(action)))
            total["top_v"] += float(sum(int(k) in top_v for k in np.flatnonzero(action)))
        if policy in DPP_POLICIES:
            queue = max(queue + cost - cfg.eta, 0.0)
        cache = post
        age += 1
        age[success] = 1
    selected = max(total["selected"], 1.0)
    selected_p_mean = total["p"] / selected
    result = {
        "version": VERSION, "seed": seed, "policy": policy, "policy_description": DESCRIPTIONS[policy],
        "discrepancy_percent": 100.0 * total["disc"] / max(total["scale"], 1e-12),
        "average_cost": total["cost"] / cfg.n_eval, "average_queue": total["queue"] / cfg.n_eval,
        "average_selected": total["selected"] / cfg.n_eval, "average_success": total["success"] / cfg.n_eval,
        "selected_p_mean": selected_p_mean,
        "channel_selection_advantage": selected_p_mean - 0.5,
        "good_channel_selection_rate": total["good"] / selected,
        "top_sensitivity_selection_share": total["top_s"] / selected, "top_variability_selection_share": total["top_v"] / selected,
        "action_hash": hashlib.sha256(actions.tobytes()).hexdigest(),
    }
    if record_aoi:
        feature_aoi_mean = aoi_sum / cfg.n_eval
        result["avg_aoi"] = float(np.mean(feature_aoi_mean))
        result["avg_std"] = float(np.std(feature_aoi_mean))
        result["feature_aoi_mean"] = feature_aoi_mean
    return result

def cer_at_three(gain: np.ndarray, raw: np.ndarray) -> float:
    relevance = np.maximum(np.asarray(gain, dtype=float), 0.0)
    if float(relevance.sum()) <= 1e-15:
        return float("nan")
    selected = np.lexsort((np.arange(len(raw)), -np.asarray(raw, dtype=float)))[:3]
    ideal = np.lexsort((np.arange(len(gain)), -relevance))[:3]
    return float(
        np.sum(relevance[selected])
        / max(np.sum(relevance[ideal]), 1e-12)
    )


def score_probe(env: Environment, predictor: LearnedVectorPredictor, trace: dict[str, np.ndarray], seed: int, policies: tuple[str, ...]) -> list[dict[str, Any]]:
    cache = cache = trace["x"][0].copy()
    age = np.ones(env.cfg.K, dtype=int)
    vhat = predictor.initial_vhat.copy()
    states = {
        policy: LinUCB(env.cfg.linucb_alpha, env.cfg.linucb_ridge)
        if policy == "LinUCB" else None
        for policy in policies
    }
    rngs = {policy: np.random.default_rng(seed_of(env.cfg.environment_seed, seed, 702, i)) for i, policy in enumerate(policies)}
    cer = {policy: [] for policy in policies}
    for t in range(env.cfg.T):
        fresh, p = trace["x"][t + 1], trace["p"][t]
        true = oracle_score(env, cache, age)
        if t >= env.cfg.warmup:
            for policy in policies:
                raw, _ = score(policy, env, cache, age, predictor, vhat, states[policy], t, rngs[policy])
                cer[policy].append(cer_at_three(true, raw))
        action = np.zeros(env.cfg.K, dtype=bool)
        action[(2 * t + np.arange(2)) % env.cfg.K] = True
        success = action & (trace["uniform"][t] < p)
        state = states.get("LinUCB")
        if state is not None:
            _, contexts = score(
                "LinUCB",
                env,
                cache,
                age,
                predictor,
                vhat,
                state,
                t,
                rngs["LinUCB"],
            )
            reward = predictor_update_reward(
                predictor,
                fresh,
                cache,
                success,
            )
            state.update(contexts, success, reward)
        update_variance(env, vhat, fresh, cache, age, success)
        cache[success] = fresh[success]
        age += 1
        age[success] = 1
    return [{"version": VERSION, "seed": seed, "policy": policy, "cer_at_3": float(np.nanmean(cer[policy]))} for policy in policies]


def axis_values(cfg: Config, axis: str) -> tuple[float, ...]:
    return {"sensitivity": cfg.sensitivity_values, "variability": cfg.variability_values, "channel": cfg.channel_values}[axis]


def setting(axis: str, value: float, cfg: Config) -> tuple[float, float, float]:
    if axis == "base":
        return base_a, base_b, base_delta
    if axis == "sensitivity":
        return value, 0.0, 0.0
    if axis == "variability":
        return 0.0, value, 0.0

    if axis == "channel":
        return 0.0, 0.0, value
    raise ValueError(axis)


def run_setting(
    axis: str,
    value: float,
    cfg: Config,
    predictor_cache: dict[float, LearnedVectorPredictor],
) -> dict[str, Any]:
    a, b, delta = setting(axis, value, cfg)
    env = make_environment(cfg, a, b)
    predictor_key = float(a)
    predictor = predictor_cache.get(predictor_key)
    if predictor is None:
        predictor_env = make_environment(cfg, a, 0.0)
        predictor = fit_predictor(predictor_env)
        predictor_cache[predictor_key] = predictor
    policies = POLICIES
    rows: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    for seed in cfg.seeds:
        tr = make_trace(env, seed, delta)
        for policy in policies:
            row = policy_rollout(policy, env, predictor, tr, seed, record_aoi=(axis == "base"))
            row.update({"axis": axis, "axis_value": value, "sensitivity_a": a, "variability_b": b, "channel_delta": delta})
            rows.append(row)
        if axis == "base":
            for row in score_probe(env, predictor, tr, seed, policies):
                row.update({"axis": axis, "axis_value": value, "sensitivity_a": a, "variability_b": b, "channel_delta": delta})
                scores.append(row)
    return {"axis": axis, "axis_value": value, "rows": rows, "scores": scores}


def mean_ci(values: Iterable[float]) -> tuple[float, float, float, int]:
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(np.mean(x))
    if n == 1:
        return mean, mean, mean, 1
    radius = float(student_t.ppf(0.975, n - 1) * np.std(x, ddof=1) / math.sqrt(n))
    return mean, mean - radius, mean + radius, n


def aggregate(rows: list[dict[str, Any]], metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, float, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["axis"]), float(row["axis_value"]), str(row["policy"])), []).append(row)
    out: list[dict[str, Any]] = []
    for (axis, value, policy), subset in sorted(groups.items()):
        item: dict[str, Any] = {"axis": axis, "axis_value": value, "policy": policy, "policy_description": DESCRIPTIONS[policy]}
        for metric in metrics:
            mean, lo, hi, n = mean_ci([float(row[metric]) for row in subset])
            item[f"mean_{metric}"], item[f"ci_low_{metric}"], item[f"ci_high_{metric}"], item["n"] = mean, lo, hi, n
        out.append(item)
    return out


def representative_rows(rows: list[dict[str, Any]], scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    policies = sorted({str(row["policy"]) for row in rows})
    representative: list[dict[str, Any]] = []
    for policy in policies:
        policy_rows = [row for row in rows if str(row["policy"]) == policy]
        policy_scores = [row for row in scores if str(row["policy"]) == policy]
        feature_aoi_mean = np.mean(
            np.asarray([row["feature_aoi_mean"] for row in policy_rows], dtype=float),
            axis=0,
        )
        representative.append({
            "policy": policy,
            "discrepancy": float(np.mean([row["discrepancy_percent"] for row in policy_rows])),
            "avg_cost": float(np.mean([row["average_cost"] for row in policy_rows])),
            "avg_aoi": float(np.mean(feature_aoi_mean)),
            "avg_std": float(np.std(feature_aoi_mean)),
            "cer_k3": float(np.nanmean([row["cer_at_3"] for row in policy_scores])),
            "avg_queue": float(np.mean([row["average_queue"] for row in policy_rows])),
        })
    return representative


def sweep_plot_ticks(values: Iterable[float]) -> list[float]:
    ticks = sorted({float(value) for value in values})
    if len(ticks) <= 6:
        return ticks
    displayed = ticks[::2]
    if displayed[-1] != ticks[-1]:
        displayed.append(ticks[-1])
    return displayed


def save_policy_table(output: Path, summary: list[dict[str, Any]]) -> None:
    by_policy = {row["policy"]: row for row in summary}
    cells = []
    for policy in POLICIES:
        row = by_policy[policy]
        cells.append([policy, f"{row['discrepancy']:.2f}", f"{row['avg_cost']:.3f}",
                      f"{row['avg_std']:.3f}", f"{row['cer_k3']:.3f}"])
    save_table_pdf(output, ["Policy", r"Disc. (%) $\downarrow$", "Cost", "AoI std",
                            r"CER $\uparrow$"], cells)


FIGURE1_CSV = "figure1_sweeps.csv"
FIGURE1_PDF = "figure1_all_methods.pdf"


def plot_figure1(summary: list[dict[str, Any]], output: Path) -> None:
    require_times_new_roman()
    panels = [
        ("sensitivity", r"$a$", "Prediction-sensitivity heterogeneity"),
        ("variability", r"$b$", "Temporal-variability heterogeneity"),
        ("channel", r"$\delta$", "Channel heterogeneity"),
    ]
    present = {row["axis"] for row in summary}
    panels = [panel for panel in panels if panel[0] in present]
    if not panels:
        raise ValueError("No sweep data to plot.")
    with plt.style.context("default"), mpl.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    }):
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(2.30 * n, 2.68), squeeze=False)
        for ax, (axis, xlabel, title) in zip(axes[0], panels):
            rows = [row for row in summary if row["axis"] == axis]
            for policy in SWEEP_PLOT_POLICIES:
                points = sorted((r for r in rows if r["policy"] == policy),
                                key=lambda r: float(r["axis_value"]))
                ax.plot([float(r["axis_value"]) for r in points],
                        [float(r["mean_discrepancy_percent"]) for r in points],
                        color=PAPER_COLORS[policy], marker=MARKERS[policy],
                        linewidth=0.85, markersize=3.2, label=policy)
            ax.set_xticks(sweep_plot_ticks(r["axis_value"] for r in rows))
            letter = {"sensitivity": "a", "variability": "b", "channel": "c"}[axis]
            ax.set_xlabel(xlabel, fontsize=10, labelpad=1)
            ax.text(0.5, -0.31, f"({letter}) {title}.", transform=ax.transAxes,
                    ha="center", va="top", fontsize=9)
            ax.tick_params(labelsize=9, pad=1.5, width=0.6, length=2.5)
            ax.grid(True, color="0.78", linewidth=0.5)
            ax.set_axisbelow(True)
        axes[0, 0].set_ylabel("Discrepancy (%)", fontsize=10, labelpad=2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        ncol = {1: 3, 2: 4, 3: len(labels)}[n]
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
                   ncol=ncol, frameon=False, fontsize=9,
                   handlelength=0.85, columnspacing=0.35, handletextpad=0.2)
        fig.subplots_adjust(left=0.58 / (2.30 * n), right=0.985,
                            bottom=0.27, top={1: 0.61, 2: 0.70, 3: 0.77}[n], wspace=0.35)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="pdf", facecolor="white", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
    print(f"Saved PDF: {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("table", "sweeps", "plot"), help=(
        "table: representative operating point; sweeps: combined heterogeneity PDF; "
        "plot: redraw the PDF from a saved sweep CSV."
    ))
    parser.add_argument("--output", type=Path, help="Output directory (separate default for smoke runs).")
    parser.add_argument("--save-csv", action="store_true", help="Also save the sweep CSV for later replotting.")
    parser.add_argument("--csv", type=Path, help="Sweep CSV to redraw (plot mode).")
    parser.add_argument("--smoke", action="store_true", help="Small one-seed simulation to check installation.")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("outputs/policy_comparison")
        if args.smoke:
            args.output = args.output / "smoke"
    if args.csv and args.mode != "plot":
        parser.error("--csv is only used in plot mode.")
    if args.save_csv and args.mode != "sweeps":
        parser.error("--save-csv is only used in sweeps mode.")
    if args.mode == "plot":
        if args.smoke:
            parser.error("--smoke only applies when simulating.")
        csv_file = args.csv or (args.output / FIGURE1_CSV)
        if not csv_file.is_file():
            parser.error(f"No sweep CSV at {csv_file}. Generate it with sweeps --save-csv.")
        with csv_file.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = {"axis", "axis_value", "policy", "mean_discrepancy_percent"}
            if not required.issubset(reader.fieldnames or ()):
                parser.error(f"Missing sweep columns in {csv_file}.")
            plot_figure1(list(reader), args.output / FIGURE1_PDF)
        return

    if args.mode == "sweeps":
        require_times_new_roman()
    cfg = Config()
    if args.smoke:
        cfg = Config(K=10, T=200, warmup=40, seeds=(0,), train_length=1000, train_burnin=100,
                     sensitivity_values=(0.0, 0.8), variability_values=(0.0, 0.8),
                     channel_values=(0.0, 0.6))
    predictor_cache: dict[float, LearnedVectorPredictor] = {}
    if args.mode == "table":
        result = run_setting("base", 0.0, cfg, predictor_cache)
        summary = representative_rows(result["rows"], result["scores"])
        write_csv(args.output / "representative_seed.csv", summary)
        destination = args.output / "representative_policy_table.pdf"
        save_policy_table(destination, summary)
        print(f"Saved table: {destination.resolve()}")
        return

    rows = []
    for axis in ("sensitivity", "variability", "channel"):
        for value in axis_values(cfg, axis):
            print(f"{axis} = {value:g}", flush=True)
            result = run_setting(axis, value, cfg, predictor_cache)
            rows.extend(result["rows"])
    summary = aggregate(rows, ("discrepancy_percent",))
    if args.save_csv:
        for row in summary:
            row["environment_seed"] = cfg.environment_seed
            row["rollout_seeds"] = ",".join(map(str, cfg.seeds))
        write_csv(args.output / FIGURE1_CSV, summary)
    plot_figure1(summary, args.output / FIGURE1_PDF)


if __name__ == "__main__":
    main()
