"""Diffusion processes: the second building block."""

import jax
import jax.numpy as jnp

from ._core import TimeSeries, as_key, grid, is_concrete, match_arg, values_of


def _integrated_decay(k, dt):
    """(1 - exp(-k dt)) / k, equal to dt when k = 0, with finite gradients."""
    small = jnp.abs(k * dt) < 1e-6
    safe = jnp.where(small, 1.0, k)
    return jnp.where(small, dt * (1 - 0.5 * k * dt), -jnp.expm1(-safe * dt) / safe)


@jax.jit
def _ou(x0, theta1, theta2, theta3, eps, dt):
    decay = jnp.exp(-theta2 * dt)
    drift = theta1 * _integrated_decay(theta2, dt)
    vol = theta3 * jnp.sqrt(_integrated_decay(2 * theta2, dt))

    def step(x, z):
        x = decay * x + drift + vol * z
        return x, x

    init = jnp.full(eps.shape[1:], x0, eps.dtype)
    return jnp.concatenate([init[None], jax.lax.scan(step, init, eps)[1]])


@jax.jit
def _cir(key, x0, theta1, theta2, theta3, eps, dt):
    """Exact noncentral chi-square transition (Glasserman, 2003, sec. 3.4)."""
    d = 4 * theta1 / theta3**2
    decay = jnp.exp(-theta2 * dt)
    c = theta3**2 * _integrated_decay(theta2, dt) / 4
    init = jnp.full(eps.shape[1:], x0, eps.dtype)

    def with_shocks(_):
        chi2 = 2 * jax.random.gamma(
            key, jnp.maximum((d - 1) / 2, 1e-3), eps.shape, eps.dtype)

        def step(x, inp):
            z, y = inp
            pos = x > 0  # sqrt has an infinite slope at zero
            root = jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0) * decay / c), 0.0)
            x = c * (y + (z + root) ** 2)
            return x, x

        return jax.lax.scan(step, init, (eps, chi2))[1]

    def poisson_mixture(_):
        def step(x, k):
            k1, k2 = jax.random.split(k)
            count = jax.random.poisson(k1, x * decay / c / 2).astype(x.dtype)
            x = c * 2 * jax.random.gamma(k2, d / 2 + count, x.shape, x.dtype)
            return x, x

        return jax.lax.scan(step, init, jax.random.split(key, eps.shape[0]))[1]

    path = jax.lax.cond(d > 1, with_shocks, poisson_mixture, None)
    return jnp.concatenate([init[None], path])


@jax.jit
def _gbm(x0, mu, sigma, eps, jumps, dt):
    increments = (mu - 0.5 * sigma**2) * dt + sigma * jnp.sqrt(dt) * eps + jumps
    log_path = jnp.concatenate([jnp.zeros_like(eps[:1]), jnp.cumsum(increments, 0)])
    return x0 * jnp.exp(log_path)


def _merton_jumps(key, shape, dtype, dt, lam, mu_z, sigma_z):
    k1, k2 = jax.random.split(key)
    count = jax.random.poisson(k1, lam * dt, shape).astype(dtype)
    mean = jnp.log1p(mu_z) - 0.5 * sigma_z**2
    return mean * count + sigma_z * jnp.sqrt(count) * jax.random.normal(k2, shape, dtype)


def _kou_jumps(key, shape, dtype, dt, lam, p, eta_up, eta_down):
    # thinning: up and down jumps are independent Poisson streams
    def total(key, rate, mean):
        k1, k2 = jax.random.split(key)
        count = jax.random.poisson(k1, rate * dt, shape).astype(dtype)
        size = jax.random.gamma(k2, jnp.maximum(count, 1.0), shape, dtype)
        return jnp.where(count > 0, size, 0.0) * mean

    k_up, k_down = jax.random.split(key)
    return total(k_up, lam * p, eta_up) - total(k_down, lam * (1 - p), eta_down)


def _coefficient(theta, name, m, n):
    """Broadcast a GBM drift/volatility to one value per step and scenario.

    The value at a step's *left* endpoint applies, so a path with ``m + 1``
    dates (as returned by :func:`simdiff`) contributes its first ``m`` rows.
    """
    theta = values_of(theta)
    if theta.ndim == 0:
        return theta
    if theta.ndim == 1:
        theta = theta[:, None]
    if theta.ndim != 2 or theta.shape[0] not in (m, m + 1) or theta.shape[1] not in (1, n):
        raise ValueError(
            f"{name!r} must be a scalar or have {m + 1} rows (dates) and {n} "
            f"columns (scenarios), got shape {theta.shape}")
    return theta[:m]


def simdiff(n, horizon, frequency="annual", model="GBM", x0=None, theta1=None,
            theta2=None, theta3=None, lambda_=None, mu_z=None, sigma_z=None,
            p=None, eta_up=None, eta_down=None, eps=None, start=None, end=None,
            key=123):
    """Simulate a diffusion, optionally driven by given shocks.

    ===== =================================================================
    model dynamics
    ===== =================================================================
    GBM   ``dX = theta1 X dt + theta2 X dW``, plus jumps if requested
    OU    ``dX = (theta1 - theta2 X) dt + theta3 dW``
    CIR   ``dX = (theta1 - theta2 X) dt + theta3 sqrt(X) dW``
    ===== =================================================================

    For GBM, ``theta1`` and ``theta2`` may be paths: feed a simulated short
    rate as the drift or a simulated *volatility* as ``theta2`` to compose
    models. OU and CIR use their exact transitions.

    Jumps (GBM only) arrive with intensity ``lambda_``. ``mu_z, sigma_z`` give
    lognormal jumps (Merton/Bates; ``mu_z`` is the mean relative jump size).
    ``p, eta_up, eta_down`` give double-exponential jumps (Kou; the ``eta``
    are the mean sizes of upward and downward log-jumps, not rates). The drift
    is not compensated for you.

    ``eps`` has shape ``(horizon * frequency, n)``, as built by
    :func:`simshocks`. CIR ignores it when ``4 theta1 <= theta3**2``.
    Other arguments are as in :func:`simshocks`.
    """
    m, dt = grid(n, horizon, frequency)
    model = match_arg(model, ("GBM", "CIR", "OU"), "model")
    needed = {"x0": x0, "theta1": theta1, "theta2": theta2}
    if model != "GBM":
        needed["theta3"] = theta3
    missing = [k for k, v in needed.items() if v is None]
    if missing:
        raise ValueError(f"model {model!r} needs {', '.join(missing)}")

    k_eps, k_aux = jax.random.split(as_key(key, 2))
    if eps is None:
        eps = jax.random.normal(k_eps, (m, n), jnp.result_type(float))
    eps = jnp.asarray(values_of(eps), float)
    if eps.shape != (m, n):
        raise ValueError(
            f"'eps' must have {m} rows (dates) and {n} columns (scenarios), got "
            f"{eps.shape}; call simshocks with the same n, horizon and frequency")

    merton, kou = (mu_z, sigma_z), (p, eta_up, eta_down)
    jump_args = (lambda_, *merton, *kou)
    if model != "GBM":
        if any(a is not None for a in jump_args):
            raise ValueError("jumps are only available for model='GBM'")
        for name in ("theta1", "theta2", "theta3"):
            if jnp.ndim(needed[name]) != 0:
                raise ValueError(f"{name!r} must be a scalar for model {model!r}")
        if model == "OU":
            out = _ou(x0, theta1, theta2, theta3, eps, dt)
        else:
            if is_concrete(x0, theta1, theta3) and (x0 < 0 or theta1 <= 0 or theta3 <= 0):
                raise ValueError("CIR needs x0 >= 0, theta1 > 0 and theta3 > 0")
            out = _cir(k_aux, x0, theta1, theta2, theta3, eps, dt)
    else:
        if theta3 is not None:
            raise ValueError("'theta3' is not used by model 'GBM'")
        jumps = 0.0
        if any(a is not None for a in jump_args):
            has_m = all(a is not None for a in (lambda_, *merton))
            has_k = all(a is not None for a in (lambda_, *kou))
            if has_m and all(a is None for a in kou):
                jumps = _merton_jumps(k_aux, eps.shape, eps.dtype, dt, lambda_, *merton)
            elif has_k and all(a is None for a in merton):
                jumps = _kou_jumps(k_aux, eps.shape, eps.dtype, dt, lambda_, *kou)
            else:
                raise ValueError("jumps need lambda_ with either (mu_z, sigma_z) "
                                 "or (p, eta_up, eta_down)")
        out = _gbm(x0, _coefficient(theta1, "theta1", m, n),
                   _coefficient(theta2, "theta2", m, n), eps, jumps, dt)

    out = TimeSeries(out, 0.0 if start is None else float(start), dt)
    return out if end is None else out.window(end=end)
