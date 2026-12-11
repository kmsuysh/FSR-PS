"""Shared environments for the nonlinear, controlled, and linear experiments.

The module intentionally contains only environment dynamics and score-related
quantities.  Training, scheduling, theorem diagnostics, and plotting live in
their corresponding runner files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / values.std(ddof=0)


def softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float) - np.max(values)
    weights = np.exp(values)
    return weights / weights.sum()


@dataclass(frozen=True)
class NonlinearVectorEnvironment:
    """Feature-separable nonlinear vector environment for the benchmark."""

    cfg: object
    a: float
    b: float
    theta: np.ndarray
    tau2: np.ndarray
    h: np.ndarray
    r: np.ndarray
    costs: np.ndarray
    U: np.ndarray

    def phi(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return (x + self.cfg.nonlinear_mix * np.tanh(self.cfg.kappa * x)) / (
            1.0 + self.cfg.nonlinear_mix
        )

    def target(self, x: np.ndarray) -> np.ndarray:
        x2 = np.atleast_2d(np.asarray(x, dtype=float))
        components = self.theta[None, :] * self.phi(x2)
        result = components @ self.U.T
        return result[0] if np.asarray(x).ndim == 1 else result

    def component_energy(self, fresh: np.ndarray, cache: np.ndarray) -> np.ndarray:
        return self.theta**2 * (self.phi(fresh) - self.phi(cache)) ** 2

    def output_energy(self, fresh: np.ndarray) -> float:
        return float(np.sum((self.theta * self.phi(fresh)) ** 2))

    @classmethod
    def create(cls, cfg: object, a: float, b: float, seed: int) -> "NonlinearVectorEnvironment":
        """Create static feature relevance, variance, cost, and mixing terms."""

        rng = np.random.default_rng(seed)
        h = standardize(rng.normal(size=cfg.K))
        r0 = rng.normal(size=cfg.K)
        candidate, best_correlation = r0.copy(), float("inf")
        for _ in range(2_000):
            proposed = rng.permutation(r0)
            correlation = abs(float(np.corrcoef(h, proposed)[0, 1]))
            if correlation < best_correlation:
                candidate, best_correlation = proposed.copy(), correlation
        r = standardize(candidate)
        costs = np.round(rng.uniform(cfg.cost_low, cfg.cost_high, size=cfg.K), 2)
        U, _ = np.linalg.qr(rng.normal(size=(cfg.K, cfg.K)))
        theta = softmax(a * h)
        tau2 = cfg.tau0**2 * np.exp(b * r) / np.mean(np.exp(b * r))
        return cls(cfg, a, b, theta, tau2, h, r, costs, U)


@dataclass(frozen=True)
class ControlledStaleRiskEnvironment:
    """Controlled score environment used by the plug-in-error diagnostic."""

    feature_weight: np.ndarray
    variability: np.ndarray
    cost: np.ndarray
    transmission_probability: np.ndarray
    instantaneous_budget: float
    eta: float
    g_max: float
    aoi_max: float
    weight_scale: float
    variability_scale: float
    aoi_scale: float

    @property
    def K(self) -> int:
        return int(self.feature_weight.size)

    @property
    def fixed_scale(self) -> float:
        return self.weight_scale * self.variability_scale * self.aoi_scale

    @classmethod
    def create(
        cls,
        *,
        k: int,
        eta: float,
        seed: int,
        g_max: float,
        instantaneous_budget: float,
        feature_weight_scale: float,
        variability_low: float,
        variability_high: float,
        cost_low: float,
        cost_high: float,
        eta_reference: float,
        transmission_probability: float,
        aoi_max: float,
    ) -> "ControlledStaleRiskEnvironment":
        rng = np.random.default_rng(seed)
        feature_weight = rng.normal(0.0, feature_weight_scale, size=k)
        variability = rng.uniform(variability_low, variability_high, size=k)
        cost = np.round(rng.uniform(cost_low, cost_high, size=k), 2)
        probability = np.full(k, transmission_probability, dtype=float)
        epsilon = 1e-12
        return cls(
            feature_weight=feature_weight,
            variability=variability,
            cost=cost,
            transmission_probability=probability,
            instantaneous_budget=float(instantaneous_budget),
            eta=min(float(eta), float(instantaneous_budget)),
            g_max=float(g_max),
            aoi_max=float(aoi_max),
            weight_scale=float(np.mean(feature_weight**2) + epsilon),
            variability_scale=float(np.mean(variability) + epsilon),
            aoi_scale=float(
                k * float(np.mean(cost))
                / (float(np.mean(probability)) * float(eta_reference) + epsilon)
            ),
        )

    def scores(
        self, aoi: np.ndarray, noise_sigma: float, noise: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return raw score, normalized score, and clipped noisy plug-in score."""

        age = np.asarray(aoi, dtype=float)
        L = self.feature_weight**2
        raw = L * self.variability * age
        normalized = (
            (L / self.weight_scale)
            * (self.variability / self.variability_scale)
            * (np.minimum(age, self.aoi_max) / self.aoi_scale)
        )
        plugin = np.clip(normalized + noise_sigma * noise, 0.0, self.g_max)
        return raw, normalized, plugin


@dataclass(frozen=True)
class LinearRandomWalkEnvironment:
    """Linear random-walk environment used by the Theorem 1 diagnostic."""

    weight: np.ndarray
    variability: np.ndarray
    cost: np.ndarray
    base_success_probability: float
    instantaneous_budget: float
    g_max: float
    aoi_max: float
    weight_scale: float
    variability_scale: float
    aoi_scale: float

    @property
    def K(self) -> int:
        return int(self.weight.size)

    @property
    def fixed_scale(self) -> float:
        return self.weight_scale * self.variability_scale * self.aoi_scale

    @classmethod
    def create(
        cls,
        *,
        k: int,
        seed: int,
        g_max: float,
        instantaneous_budget: float,
        weight_scale: float,
        variability_low: float,
        variability_high: float,
        cost_low: float,
        cost_high: float,
        eta_reference: float,
        transmission_probability: float,
        aoi_max: float,
    ) -> "LinearRandomWalkEnvironment":
        rng = np.random.default_rng(seed)
        weight = rng.normal(0.0, weight_scale, size=k)
        variability = rng.uniform(variability_low, variability_high, size=k)
        cost = np.round(rng.uniform(cost_low, cost_high, size=k), 2)
        epsilon = 1e-12
        return cls(
            weight=weight,
            variability=variability,
            cost=cost,
            base_success_probability=float(transmission_probability),
            instantaneous_budget=float(instantaneous_budget),
            g_max=float(g_max),
            aoi_max=float(aoi_max),
            weight_scale=float(np.mean(weight**2) + epsilon),
            variability_scale=float(np.mean(variability) + epsilon),
            aoi_scale=float(
                k * float(np.mean(cost))
                / (float(transmission_probability) * float(eta_reference) + epsilon)
            ),
        )

    def output(self, x: np.ndarray) -> float:
        return float(np.dot(self.weight, np.asarray(x, dtype=float)))

    def raw_score(self, aoi: np.ndarray) -> np.ndarray:
        return self.weight**2 * self.variability * np.asarray(aoi, dtype=float)

    def fsr_ps_score(self, aoi: np.ndarray) -> np.ndarray:
        age = np.asarray(aoi, dtype=float)
        weight_score = self.weight**2 / self.weight_scale
        variability_score = self.variability / self.variability_scale
        age_score = np.minimum(age, self.aoi_max) / self.aoi_scale
        score = weight_score * variability_score * age_score
        return np.clip(score, 0.0, self.g_max)
