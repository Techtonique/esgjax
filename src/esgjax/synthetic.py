"""Diverse synthetic return paths, one random parameter set per path."""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ._core import TimeSeries, as_key, grid, is_concrete, match_arg
from .models import rsvjd
from .pricing import calculatereturns

JUMP_TYPES = ("normal", "log_normal", "exponential")
NOISE_TYPES = ("normal", "student_t")


class SyntheticReturns(NamedTuple):
    returns: jax.Array
    variance: jax.Array
    regime: jax.Array


class DiversePaths(NamedTuple):
    """``paths`` holds arrays of shape ``(horizon, n_paths)``; ``parameters``
    maps each parameter name to its ``n_paths`` sampled values."""

    paths: SyntheticReturns
    parameters: dict[str, Any]


@partial(jax.jit, static_argnames="n")
def _path(key, n, q):
    k = jax.random.split(key, 9)
    dtype = jnp.result_type(float)
    z_vol = jax.random.normal(k[0], (n,), dtype)
    z_ret = jax.random.normal(k[1], (n,), dtype)

    def switch(state, w):
        state = (w < jnp.where(state == 1, q["p_stay_high"], q["p_to_high"])).astype(int)
        return state, state

    regime = jax.lax.scan(switch, 0, jax.random.uniform(k[2], (n - 1,), dtype))[1]
    regime = jnp.concatenate([jnp.zeros(1, regime.dtype), regime])
    level = jnp.where(regime == 1, q["theta"] * q["theta_high_multiplier"], q["theta"])
    speed = jnp.where(regime == 1, q["kappa"] * q["kappa_high_multiplier"], q["kappa"])

    def step(v, inp):
        th, ka, z = inp
        new = jnp.maximum(v + ka * (th - v) + q["sigma_v"] * jnp.sqrt(v) * z, 0.0)
        return new, (new, v)

    v0 = jnp.asarray(q["theta"], dtype)
    _, (var, prev) = jax.lax.scan(step, v0, (level[1:], speed[1:], z_vol[1:]))
    rho = q["rho"]
    diffusion = jnp.sqrt(prev) * (rho * z_vol[1:] + jnp.sqrt(1 - rho**2) * z_ret[1:])

    s, z = q["sigma_jump"], jax.random.normal(k[3], (n - 1,), dtype)
    sizes = jnp.stack([
        s * z,
        jnp.expm1(s * z - 0.5 * s**2),
        s * jax.random.laplace(k[4], (n - 1,), dtype)])  # random sign times exponential
    hit = jax.random.uniform(k[5], (n - 1,), dtype) < -jnp.expm1(-q["lambda_jump"])
    r = q["mu"] + diffusion + jnp.where(hit, sizes[q["jump_type"]], 0.0)

    df = q["noise_df"]
    noise = jnp.stack([
        jax.random.normal(k[6], (n,), dtype),
        jax.random.t(k[7], df, (n,), dtype) * jnp.sqrt((df - 2) / df)])
    r = jnp.concatenate([jnp.zeros(1, dtype), r]) + q["noise_scale"] * noise[q["noise_type"]]
    return SyntheticReturns(r, jnp.concatenate([v0[None], var]), regime)


def generate_synthetic_returns(
        n_days=2520, mu=0.0002, kappa=0.05, theta=0.0001, sigma_v=0.01, rho=-0.7,
        lambda_jump=0.05, jump_size_dist="normal", sigma_jump=0.02,
        noise_dist="normal", noise_scale=0.0005, noise_df=5.0,
        transition_matrix=((0.99, 0.01), (0.03, 0.97)), theta_high_multiplier=3.0,
        kappa_high_multiplier=2.0, key=123):
    """One path of daily returns: regime-switching Heston, jumps and noise.

    Parameters are per day. Regime 1 is the high-volatility one; row ``i`` of
    ``transition_matrix`` holds the probabilities of leaving regime ``i``
    towards regimes 0 and 1. ``jump_size_dist`` is one of "normal",
    "log_normal", "exponential"; ``noise_dist`` is "normal" or "student_t".
    """
    if n_days < 2:
        raise ValueError("'n_days' must be at least 2")
    P = jnp.asarray(transition_matrix, float)
    if is_concrete(P) and (P.shape != (2, 2) or not jnp.allclose(P.sum(1), 1, atol=1e-6)):
        raise ValueError("'transition_matrix' must be 2x2 with rows summing to 1")
    if is_concrete(noise_df) and noise_df <= 2:
        raise ValueError("'noise_df' must exceed 2")
    q = dict(
        mu=mu, kappa=kappa, theta=theta, sigma_v=sigma_v, rho=rho,
        lambda_jump=lambda_jump, sigma_jump=sigma_jump, noise_scale=noise_scale,
        noise_df=noise_df, p_to_high=P[0, 1], p_stay_high=P[1, 1],
        theta_high_multiplier=theta_high_multiplier,
        kappa_high_multiplier=kappa_high_multiplier,
        jump_type=JUMP_TYPES.index(match_arg(jump_size_dist, JUMP_TYPES, "jump_size_dist")),
        noise_type=NOISE_TYPES.index(match_arg(noise_dist, NOISE_TYPES, "noise_dist")))
    return _path(as_key(key, 6), n_days, q)


def generate_diverse_sv_paths(n_paths=10000, horizon=1260, jump_type="mixed",
                              include_regime_switching=True, key=123):
    """Many paths of :func:`generate_synthetic_returns`, each with its own
    randomly drawn parameters, simulated in one vectorised call.

    ``horizon`` is in days. ``jump_type`` is "mixed" or one jump distribution.
    """
    if horizon < 2:
        raise ValueError("'horizon' must be at least 2")
    jump_type = match_arg(jump_type, ("mixed",) + JUMP_TYPES, "jump_type")
    k_par, k_path = jax.random.split(as_key(key, 7))
    keys = iter(jax.random.split(k_par, 24))
    shape = (n_paths,)

    def unif(lo, hi):
        return jax.random.uniform(next(keys), shape, float, lo, hi)

    def pick(options):
        which = jax.random.randint(next(keys), shape, 0, len(options))
        return lambda opts: jnp.stack(opts)[which, jnp.arange(n_paths)]

    q = dict(mu=unif(-5e-4, 5e-4), kappa=unif(0.02, 0.15), theta=unif(5e-5, 3e-4),
             sigma_v=unif(0.005, 0.03), rho=unif(-0.85, -0.4))
    bands = [unif(0.005, 0.02), unif(0.02, 0.08), unif(0.08, 0.15)]
    q["lambda_jump"] = pick(bands)(bands)
    if jump_type == "mixed":
        q["jump_type"] = jax.random.choice(
            next(keys), 3, shape, p=jnp.array([0.4, 0.4, 0.2]))
    else:
        q["jump_type"] = jnp.full(shape, JUMP_TYPES.index(jump_type))
    q["sigma_jump"] = unif(0.01, 0.05)
    q["noise_type"] = jax.random.bernoulli(next(keys), 0.3, shape).astype(int)
    q["noise_scale"], q["noise_df"] = unif(1e-5, 2e-4), unif(3.0, 8.0)
    if include_regime_switching:
        # persistent, mean-reverting and rapidly switching regimes
        stay_low = [unif(0.97, 0.995), unif(0.85, 0.92), unif(0.7, 0.8)]
        to_low = [unif(0.01, 0.05), unif(0.08, 0.15), unif(0.2, 0.3)]
        take = pick(stay_low)
        q["p_to_high"], q["p_stay_high"] = 1 - take(stay_low), 1 - take(to_low)
        q["theta_high_multiplier"] = unif(2.0, 5.0)
        q["kappa_high_multiplier"] = unif(1.5, 3.0)
    else:
        q["p_to_high"] = q["p_stay_high"] = jnp.zeros(shape)
        q["theta_high_multiplier"] = q["kappa_high_multiplier"] = jnp.ones(shape)

    paths = jax.vmap(lambda k, q: _path(k, horizon, q), out_axes=1)(
        jax.random.split(k_path, n_paths), q)
    return DiversePaths(paths, q)


def generate_svjd(n_series=100, horizon=1, frequency="daily", type_return="log", key=123):
    """Returns of ``n_series`` Bates paths, each with random parameters that
    satisfy the Feller condition. ``horizon`` is in years."""
    grid(n_series, horizon, frequency)

    def one(key):
        k = jax.random.split(key, 5)

        # rejection sampling with a fixed number of candidates (about 4 in 5 pass)
        many = (64,)
        kappa = jax.random.uniform(k[0], many, float, 1.0, 10.0)
        theta = jax.random.uniform(k[1], many, float, 0.02, 0.06)
        volvol = jax.random.uniform(k[2], many, float, 0.1, 0.8)
        i = jnp.argmax(2 * kappa * theta >= volvol**2)
        s = jax.random.split(k[3], 7)

        def draw(j, lo, hi):
            return jax.random.uniform(s[j], (), float, lo, hi)

        prices = rsvjd(
            n=1, horizon=horizon, freq=frequency, method="classic", key=k[4],
            S0=draw(0, 50, 150), V0=draw(1, 0.01, 0.09), r0=draw(2, 0.0, 0.05),
            kappa=kappa[i], theta=theta[i], volvol=volvol[i], rho=draw(3, -0.9, -0.3),
            lambda_=draw(4, 0.01, 0.2), mu_J=draw(5, -0.1, 0.1), sigma_J=draw(6, 0.05, 0.3))
        return calculatereturns(prices, type_return).values[:, 0]

    out = jax.vmap(one, out_axes=1)(jax.random.split(as_key(key, 8), n_series))
    dt = grid(n_series, horizon, frequency)[1]
    return TimeSeries(out, dt, dt)
