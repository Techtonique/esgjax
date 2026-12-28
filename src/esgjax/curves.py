"""Yield-curve interpolation, extrapolation and forward rates."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._core import TimeSeries, grid, is_concrete, match_arg

SPLINES = ("fmm", "natural", "monoH.FC", "hyman", "HCSPL")
COMPOUNDING = ("simple", "continuous")


class YieldCurve(NamedTuple):
    """A fitted curve on the output maturities.

    ``forwards`` are instantaneous forward rates, ``-d log P(0,T) / dT``.
    ``residuals`` are fitted minus observed zero rates at the inputs.
    """

    maturities: jax.Array
    rates: jax.Array
    prices: jax.Array
    forwards: jax.Array
    coefficients: Any
    residuals: jax.Array


def _price(rate, t, compounding):
    return 1 / (1 + rate * t) if compounding == "simple" else jnp.exp(-rate * t)


def _rate(price, t, compounding):
    return (1 / price - 1) / t if compounding == "simple" else -jnp.log(price) / t


# --- splines: every method is a cubic Hermite spline with its own slopes ----


def _c2_slopes(x, y, natural):
    n = x.shape[0]
    h, d = jnp.diff(x), jnp.diff(y) / jnp.diff(x)
    i = jnp.arange(1, n - 1)
    A = jnp.zeros((n, n), y.dtype)
    A = A.at[i, i - 1].set(h[:-1]).at[i, i].set(2 * (h[:-1] + h[1:])).at[i, i + 1].set(h[1:])
    rhs = jnp.zeros(n, y.dtype).at[1:-1].set(6 * jnp.diff(d))
    A = A.at[0, 0].set(1).at[-1, -1].set(1)
    if not natural and n > 3:
        # fmm: the end cubics match the cubic through the four end points
        def third(x, d):
            dd = jnp.diff(d) / (x[2:] - x[:-2])
            return 6 * (dd[1] - dd[0]) / (x[3] - x[0])

        A = A.at[0, 1].set(-1).at[-1, -2].set(-1)
        rhs = rhs.at[0].set(-h[0] * third(x[:4], d[:3]))
        rhs = rhs.at[-1].set(h[-1] * third(x[-4:], d[-3:]))
    M = jnp.linalg.solve(A, rhs)
    left = d - h * (2 * M[:-1] + M[1:]) / 6
    last = d[-1] + h[-1] * (2 * M[-1] + M[-2]) / 6
    return jnp.append(left, last)


def _slopes(x, y, method):
    h, d = jnp.diff(x), jnp.diff(y) / jnp.diff(x)
    if method == "HCSPL":
        mid = (d[1:] * h[:-1] + d[:-1] * h[1:]) / (h[:-1] + h[1:])
        return jnp.concatenate([2 * d[:1] - mid[:1], mid, 2 * d[-1:] - mid[-1:]])
    if method == "monoH.FC":  # Fritsch-Carlson
        b = jnp.concatenate([d[:1], (d[1:] + d[:-1]) / 2, d[-1:]])
        flat = d == 0
        safe = jnp.where(flat, 1.0, d)
        a1, a2 = b[:-1] / safe, b[1:] / safe
        r2 = a1**2 + a2**2
        tau = jnp.where(r2 > 9, 3 / jnp.sqrt(jnp.where(r2 > 9, r2, 9.0)), 1.0)
        tau = jnp.where(flat, 0.0, tau)
        lim = jnp.minimum(jnp.append(tau, 1.0), jnp.insert(tau, 0, 1.0))
        return b * lim
    b = _c2_slopes(x, y, method == "natural")
    if method == "hyman":
        s0, s1 = jnp.insert(d, 0, d[0]), jnp.append(d, d[-1])
        cap = 3 * jnp.minimum(jnp.abs(s0), jnp.abs(s1))
        sign = jnp.where(s0 * s1 > 0, s1, b)
        b = jnp.where(sign >= 0, jnp.clip(b, 0, cap), jnp.clip(b, -cap, 0))
    return b


def _hermite(x, y, b, t):
    i = jnp.clip(jnp.searchsorted(x, t, side="right") - 1, 0, x.shape[0] - 2)
    h = x[i + 1] - x[i]
    s = (t - x[i]) / h
    d = (y[i + 1] - y[i]) / h
    c2 = 3 * d - 2 * b[i] - b[i + 1]
    c3 = b[i] + b[i + 1] - 2 * d
    return y[i] + h * s * (b[i] + s * (c2 + s * c3))


# --- Nelson-Siegel(-Svensson) and Smith-Wilson ------------------------------


def _loading(g):
    small = jnp.abs(g) < 1e-6
    safe = jnp.where(small, 1.0, g)
    return jnp.where(small, 1 - g / 2, -jnp.expm1(-safe) / safe)


def _design(t, lam):
    """Loadings of level, slope and one curvature per decay parameter."""
    cols = [jnp.ones_like(t), _loading(t / lam[0])]
    cols += [_loading(t / lk) - jnp.exp(-t / lk) for lk in lam]
    return jnp.stack(cols, -1)


def _fit_ns(u, y, n_decay, ufr):
    """Least squares by variable projection.

    The model is linear once the decay parameters are fixed, so only those are
    searched, on a grid that is repeatedly refined, instead of launching a
    multi-start optimiser over all parameters.
    """
    lo0 = jnp.array([0.05, 3.0][:n_decay], y.dtype)
    hi0 = jnp.array([3.0, 6.0][:n_decay], y.dtype)
    size = 64 if n_decay == 1 else 24
    unit = jnp.linspace(0, 1, size, dtype=y.dtype)
    mesh = jnp.stack(jnp.meshgrid(*[unit] * n_decay, indexing="ij"), -1).reshape(-1, n_decay)

    def betas(lam):
        X = _design(u, lam)
        if ufr is None:
            return jnp.linalg.lstsq(X, y)[0]
        rest = jnp.linalg.lstsq(X[:, 1:], y - ufr)[0]
        return jnp.concatenate([jnp.full(1, ufr, y.dtype), rest])

    def sse(lam):
        return jnp.sum((_design(u, lam) @ betas(lam) - y) ** 2)

    def refine(_, box):
        lo, hi = box
        cand = lo + mesh * (hi - lo)
        best = cand[jnp.argmin(jax.vmap(sse)(cand))]
        width = 2 * (hi - lo) / (size - 1)
        return jnp.maximum(best - width, lo0), jnp.minimum(best + width, hi0)

    lo, hi = jax.lax.stop_gradient(jax.lax.fori_loop(0, 7, refine, (lo0, hi0)))
    lam = (lo + hi) / 2
    # A Newton step with a frozen Hessian leaves the optimum in place but gives
    # it the derivative prescribed by the implicit function theorem.
    H = jax.lax.stop_gradient(jax.hessian(sse)(lam))
    step = jnp.linalg.solve(H, jax.grad(sse)(lam))
    inside = jnp.all((lam > lo0 + 1e-3) & (lam < hi0 - 1e-3))
    good = jax.lax.stop_gradient(
        inside & jnp.all(jnp.isfinite(step)) & jnp.all(jnp.abs(step) < 1e-2))
    lam = lam - jnp.where(good, step, 0.0)
    return jnp.concatenate([betas(lam), lam])


def _wilson(t, u, alpha, ufr):
    t, u = t[..., None], u
    lo, hi = jnp.minimum(t, u), jnp.maximum(t, u)
    return jnp.exp(-ufr * (t + u)) * (
        alpha * lo - 0.5 * (jnp.exp(-alpha * (hi - lo)) - jnp.exp(-alpha * (hi + lo))))


def _fit_sw(u, p, alpha, ufr):
    xi = jnp.linalg.solve(_wilson(u, u, alpha, ufr), p - jnp.exp(-ufr * u))
    return lambda t: jnp.exp(-ufr * t) + _wilson(t, u, alpha, ufr) @ xi


def _forward(price):
    return lambda t: -jax.grad(lambda s: jnp.log(price(s)))(t)


def _calibrate_alpha(u, p, ufr, t_star, tol=3e-4):
    """Smallest alpha >= 0.1 whose forward at ``t_star`` is within ``tol`` of UFR."""
    alphas = 0.1 + 1e-3 * jnp.arange(901)
    gap = jax.lax.map(
        lambda a: jnp.abs(_forward(_fit_sw(u, p, a, ufr))(t_star) - ufr), alphas,
        batch_size=128)
    ok = gap < tol
    return alphas[jnp.argmax(ok)], ok.any()


def _curve(yM, p, matsin, matsout, method, compounding, UFR, T_UFR, extrapolate):
    if (yM is None) == (p is None):
        raise ValueError("give either yields 'yM' or prices 'p'")
    match_arg(compounding, COMPOUNDING, "compounding")
    u, t = jnp.asarray(matsin, float), jnp.atleast_1d(jnp.asarray(matsout, float))
    if is_concrete(u, t) and (float(u.min()) <= 0 or float(t.min()) <= 0):
        raise ValueError("maturities must be positive")
    if p is None:
        y = jnp.asarray(yM, float)
        p = _price(y, u, compounding)
    else:
        p = jnp.asarray(p, float)
        y = _rate(p, u, compounding)

    if method in ("NS", "SV"):
        coef = _fit_ns(u, y, 1 if method == "NS" else 2, UFR if extrapolate else None)
        n_beta = 3 if method == "NS" else 4

        def price(s):
            return _price(_design(s, coef[n_beta:]) @ coef[:n_beta], s, compounding)
    elif method == "SW":
        alpha = jnp.asarray(0.1, float)
        if extrapolate:
            alpha, ok = _calibrate_alpha(u, p, UFR, u.max() + T_UFR)
            if is_concrete(ok) and not ok:
                raise ValueError("no alpha <= 1 reaches the UFR within T_UFR; raise T_UFR")
        price = _fit_sw(u, p, alpha, UFR)
        coef = {"alpha": alpha}
    else:
        x, z = jnp.insert(u, 0, 0.0), jnp.insert(p, 0, 1.0)
        b, coef = _slopes(x, z, method), None

        def price(s):
            return _hermite(x, z, b, s)

    P, fwd = jax.vmap(price)(t), jax.vmap(_forward(price))(t)
    resid = _rate(jax.vmap(price)(u), u, compounding) - y
    return YieldCurve(t, _rate(P, t, compounding), P, fwd, coef, resid)


def ycinter(yM=None, p=None, matsin=None, matsout=None, method="NS",
            compounding="simple", UFR=0.042):
    """Interpolate a yield curve from yields ``yM`` or zero-coupon prices ``p``.

    ``method``: "NS" (Nelson-Siegel), "SV" (Svensson), "SW" (Smith-Wilson,
    which uses ``UFR``), or a spline on discount factors: "HCSPL", "fmm",
    "natural", "monoH.FC", "hyman". ``compounding`` says how zero rates are
    quoted: "simple", ``P = 1/(1 + L T)``, or "continuous".
    """
    method = match_arg(method, ("NS", "SV", "SW") + SPLINES, "method")
    if is_concrete(matsin, matsout) and np.max(matsout) > np.max(matsin) + 1e-9:
        raise ValueError("output maturities exceed the inputs; use ycextra")
    return _curve(yM, p, matsin, matsout, method, compounding, UFR, None, False)


def ycextra(yM=None, p=None, matsin=None, matsout=None, method="NS", UFR=None,
            T_UFR=None, compounding="simple"):
    """Extrapolate a yield curve towards an ultimate forward rate ``UFR``.

    For "NS" and "SV" the long-term level is set to ``UFR``. For "SW" the
    convergence speed is raised until the forward rate is within 3bp of ``UFR``
    at ``max(matsin) + T_UFR``.
    """
    method = match_arg(method, ("NS", "SV", "SW"), "method")
    if UFR is None or (method == "SW" and T_UFR is None):
        raise ValueError("'UFR' is required, and 'T_UFR' too for method 'SW'")
    return _curve(yM, p, matsin, matsout, method, compounding, UFR, T_UFR, True)


def _discount_curve(u, rates, t, method, compounding, UFR=0.0345):
    """P(0, t) on a grid that may include t = 0."""
    t = jnp.asarray(t, float)
    safe = jnp.where(t > 0, t, jnp.asarray(u, float)[0])
    P = ycinter(yM=rates, matsin=u, matsout=safe, method=method,
                compounding=compounding, UFR=UFR).prices
    return jnp.where(t > 0, P, 1.0)


def esgfwdrates(in_maturities, in_zerorates, n, horizon, out_frequency="annual",
                method="fmm", compounding="simple", UFR=0.0345):
    """Period forward rates implied by a zero curve, one column per scenario.

    Row ``t`` holds the forward rate over ``[t, t + deltat]``. ``compounding``
    applies to the input zero rates and to the output. If ``horizon`` equals
    the last input maturity, the final row repeats the previous one.
    """
    m, dt = grid(n, horizon, out_frequency)
    method = match_arg(method, SPLINES + ("SW", "NS", "SV"), "method")
    last = float(np.max(np.asarray(in_maturities)))
    if horizon > last + 1e-9:
        raise ValueError("not enough maturities for the provided horizon")
    t = dt * np.arange(m + 2)
    inside = t[-1] <= last + 1e-9
    t = np.minimum(t if inside else t[:-1], last)
    P = _discount_curve(in_maturities, in_zerorates, t, method, compounding, UFR)
    ratio = P[:-1] / P[1:]
    fwd = (ratio - 1) / dt if compounding == "simple" else jnp.log(ratio) / dt
    if not inside:
        fwd = jnp.append(fwd, fwd[-1])
    return TimeSeries(jnp.broadcast_to(fwd[:, None], (m + 1, n)), 0.0, dt)
