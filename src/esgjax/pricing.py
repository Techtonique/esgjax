"""Discounting, Monte Carlo prices and returns."""

import jax.numpy as jnp
import numpy as np

from ._core import TimeSeries, match_arg


def _split(x, name):
    if isinstance(x, TimeSeries):
        v = x.values
        return (v[:, None] if v.ndim == 1 else v), x
    if jnp.ndim(x) != 0:
        raise TypeError(f"{name!r} must be a scalar or a TimeSeries")
    return x, None


def esgdiscountfactor(r, X, origin=None):
    """Pathwise discounted values ``X(t) exp(-int_origin^t r ds)``.

    ``r`` and ``X`` are scalars or :class:`TimeSeries`. The value of ``r`` at a
    date applies until the next one, so the factor at ``origin`` is 1 and a
    price simulated by :func:`simdiff` with drift ``r`` is an exact discrete
    martingale once discounted. ``X`` may sit on a coarser grid than ``r``.

    ``origin`` is the valuation date for a scalar ``r`` (default: the first
    date of ``X``); a rate path always discounts to its own first date. Two
    scalars give ``X exp(-r)``.
    """
    rv, rts = _split(r, "r")
    Xv, Xts = _split(X, "X")
    if rts is None and Xts is None:
        return Xv * jnp.exp(-rv)
    if rts is None:
        t0 = Xts.start if origin is None else origin
        return TimeSeries(
            Xv * jnp.exp(-rv * (Xts.time - t0))[:, None], Xts.start, Xts.deltat)
    if origin is not None:
        raise ValueError("'origin' only applies to a scalar 'r'")
    log_d = jnp.concatenate([jnp.zeros_like(rv[:1]), -jnp.cumsum(rv, 0) * rts.deltat])
    if Xts is None:
        return TimeSeries(Xv * jnp.exp(log_d[:-1]), rts.start, rts.deltat)
    pos = (Xts.time - rts.start) / rts.deltat
    idx = np.rint(pos).astype(int)
    if np.abs(pos - idx).max() > 1e-6 or idx.min() < 0 or idx.max() > len(rts):
        raise ValueError("the dates of 'X' must lie on the time grid of 'r'")
    return TimeSeries(Xv * jnp.exp(log_d[idx]), Xts.start, Xts.deltat)


def esgmcprices(r, X, maturity=None, origin=None):
    """Monte Carlo prices: mean discounted value at each date, or at ``maturity``."""
    Y = esgdiscountfactor(r, X, origin)
    if not isinstance(Y, TimeSeries):
        return Y
    Z = Y.map(lambda v: v.mean(axis=1))
    return Z if maturity is None else Z.values[Z.index(maturity)]


def calculatereturns(x, type="basic"):
    """Simple ("basic") or log ("log") returns, dated at the end of each period."""
    type = match_arg(type, ("basic", "log"), "type")
    v = x.values
    out = v[1:] / v[:-1] - 1 if type == "basic" else jnp.diff(jnp.log(v), axis=0)
    return TimeSeries(out, x.start + x.deltat, x.deltat)
