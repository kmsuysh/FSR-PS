"""Fixed-scale learned FSR-PS diagnostics, reported in original reward units."""

import hashlib
import math

import numpy as np

from policy_comparison import benchmark as bm


def fixed_reference_scale(env):
    """Pre-evaluation reference from nine-point Gauss–Hermite quadrature."""
    cfg = env.cfg
    node, weight = np.polynomial.hermite.hermgauss(9)
    node, weight = math.sqrt(2.) * node, weight / math.sqrt(math.pi)
    x = np.sqrt(env.tau2)[None, :] * node[:, None]
    with np.errstate(over="ignore"):
        sech2 = 1. / np.cosh(cfg.kappa * x) ** 2
    derivative = (1. + cfg.nonlinear_mix * cfg.kappa * sech2) / (1. + cfg.nonlinear_mix)
    relevance = float(np.mean(env.theta ** 2 * np.sum(weight[:, None] * derivative ** 2, axis=0)))
    variability = float(np.mean(env.tau2))
    request_rate = min(cfg.eta / (cfg.K * float(np.mean(env.costs))), 1.)
    success_rate = float(np.clip(.5 * request_rate, 1e-6, 1.))
    expected_rho_age = success_rate * cfg.rho / (1. - (1. - success_rate) * cfg.rho)
    staleness = float(2. * (1. - expected_rho_age))
    scale = relevance * variability * staleness
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid appendix fixed reference scale.")
    return scale


def ar1_conditional_second_moment(cache, age, tau2, rho):
    """E[(X_t-cache)^2 | F_t] under the independent AR(1) source model.

    X_t|F_t ~ N(rho**A*cache, tau2*(1-rho**(2*A))).
    Scheduling/channel randomness carries no extra information about hidden
    innovations; successful past observations determine cache and age.
    tau2 is STATIONARY variance, not innovation variance.
    """
    age = np.asarray(age, dtype=float)
    if not 0 < rho < 1 or np.any(age < 0):
        raise ValueError("Require 0 < rho < 1 and nonnegative age.")
    one_minus_rho_a = -np.expm1(age * math.log(rho))
    variance = np.asarray(tau2) * (-np.expm1(2 * age * math.log(rho)))
    bias_squared = (one_minus_rho_a * np.asarray(cache)) ** 2
    return variance + bias_squared


def mlp_sensitivity_bound(predictor):
    """A global weighted-Lipschitz bound for THIS frozen tanh residual MLP.

    The derivative of tanh lies in [0,1]. Entrywise |J_kj| <= M_kj with
      M = (|Wskip + .5 Win Wout| + .5 |Win| |Wout|) * yscale / xscale.
    Put H=M M^T and w=xscale>0. The nonnegative symmetric H satisfies
      a^T H a <= sum_k ((H w)_k/w_k) a_k^2.
    Thus ||f(x)-f(y)||^2 <= sum L2_k*(x_k-y_k)^2 for all x,y.
    Training-average Jacobian energies are NOT used as certified bounds.
    """
    wi, wo, ws = predictor.w_input, predictor.w_output, predictor.w_skip
    center = ws + 0.5 * (wi @ wo)
    radius = 0.5 * (np.abs(wi) @ np.abs(wo))
    M = (np.abs(center) + radius) * (
        predictor.y_scale[None, :] / predictor.x_scale[:, None])
    H = M @ M.T
    w = predictor.x_scale.copy()
    L2 = (H @ w) / w
    # Small numerical margin; not interval-arithmetic certification.
    L2 *= 1.0 + 1e-12
    if np.any(~np.isfinite(L2)) or np.any(L2 < 0):
        raise FloatingPointError("Invalid sensitivity coefficients.")
    return L2, M


def learned_trajectory(env, predictor, trace, seed, reference_scale):
    """Run the fixed-scale FSR-PS decision rule, recording pre-decision state."""
    cfg = env.cfg
    probability = trace["p"]
    pre_cache, pre_age, post_cache, plugin = (
        np.empty((cfg.T, cfg.K)) for _ in range(4)
    )
    queue_pre = np.empty(cfg.T)
    actions = np.empty((cfg.T, cfg.K), dtype=np.uint8)
    cache = trace["x"][0].copy()
    age = np.ones(cfg.K, dtype=int)
    vhat = predictor.initial_vhat.copy()
    queue = 0.0
    rng = np.random.default_rng(bm.seed_of(cfg.environment_seed, seed, 701, bm.POLICIES.index("FSR-PS")))
    for t in range(cfg.T):
        fresh = trace["x"][t + 1]
        p = probability[t]
        pre_cache[t], pre_age[t], queue_pre[t] = cache, age, queue
        raw, _ = bm.score("FSR-PS", env, cache, age, predictor, vhat, None, t, rng)
        plugin[t] = np.clip(raw / reference_scale, 0., 1e6)
        action = bm.select_dpp(env, cfg.V_dpp * p * plugin[t] - queue * env.costs)
        actions[t] = action
        success = action & (trace["uniform"][t] < p)
        bm.update_variance(env, vhat, fresh, cache, age, success)
        cache[success] = fresh[success]
        post_cache[t] = cache
        age += 1
        age[success] = 1
        queue = max(queue + float(action @ env.costs) - cfg.eta, 0.)
    # The ideal score is evaluated offline on the recorded trajectory.
    sensitivity, _ = mlp_sensitivity_bound(predictor)
    conditional_gap = ar1_conditional_second_moment(pre_cache, pre_age, env.tau2, cfg.rho)
    ideal = np.maximum(conditional_gap * sensitivity, 0.) / reference_scale
    return actions, ideal, plugin, queue_pre, post_cache


def per_slot_comparator(env, ideal, probability, queue_pre, scale, rhs):
    """Price correction and reward lower bound under a per-slot spending limit."""
    cfg = env.cfg
    limit = min(cfg.eta, cfg.slot_budget)
    actions = np.empty((cfg.T, cfg.K), dtype=np.uint8)
    for t in range(cfg.T):
        utility = probability[t] * ideal[t] - queue_pre[t] / cfg.V_dpp * env.costs
        actions[t], _ = bm.knapsack_selection(utility, env.costs, limit)
    costs = actions @ env.costs
    gamma = scale * (np.mean(queue_pre * (costs - cfg.eta)) / cfg.V_dpp)
    reward = scale * np.sum(actions * probability * ideal, axis=1).mean()
    return dict(per_slot_price_correction=gamma, per_slot_reward_lower_bound=reward - gamma - rhs)


def evaluate(env, predictor, seed, exact=False):
    cfg = env.cfg
    scale = fixed_reference_scale(env)
    trace = bm.make_trace(env, seed, bm.base_delta)
    actions, ideal, plugin, queue_pre, post_cache = learned_trajectory(env, predictor, trace, seed, scale)
    probability = trace["p"]
    uniform_errors = []
    for difference in probability * (ideal - plugin):
        _, positive = bm.knapsack_selection(difference, env.costs, cfg.slot_budget)
        _, negative = bm.knapsack_selection(-difference, env.costs, cfg.slot_budget)
        uniform_errors.append(max(positive, negative))
    delta = scale * np.mean(uniform_errors)
    drift_over_v = scale * (0.5 * max(cfg.eta**2, (cfg.slot_budget - cfg.eta)**2)) / cfg.V_dpp
    rhs = drift_over_v + 2 * delta
    result = dict(a=env.a, b=env.b, V=cfg.V_dpp, seed=seed, fixed_reference_scale=scale,
                  action_hash=hashlib.sha256(actions.tobytes()).hexdigest(),
                  score_mae_reported=scale * np.mean(np.abs(ideal - plugin)),
                  Delta_T_empirical=delta, B_over_V=drift_over_v, two_Delta_T=2 * delta)
    if exact:
        from controlled_score_perturbations.nonlinear import exact_priced_trajectory_benchmark
        _, bench = exact_priced_trajectory_benchmark(ideal, probability, env.costs, queue_pre, cfg)
        benchmark = bench["benchmark_priced_reward_scaled"]
        algorithm_reward = scale * np.sum(actions * probability * ideal, axis=1).mean()
        u_star = scale * (ideal.sum(axis=1).mean() - benchmark)
        loss = .5 * np.sum((predictor.predict(trace["x"][1:]) -
                            predictor.predict(post_cache)) ** 2, axis=1).mean()
        result.update(benchmark_priced_reward_raw=scale * benchmark, U_star_raw=u_star,
                      theorem2_lhs_gap_raw=scale * benchmark - algorithm_reward,
                      theorem2_rhs_raw=rhs, avg_loss_raw=loss,
                      loss_minus_half_U_star_raw=loss - .5*u_star,
                      corollary1_correction_rhs_raw=.5*rhs)
        result.update(per_slot_comparator(env, ideal, probability, queue_pre, scale, rhs))
    return result
