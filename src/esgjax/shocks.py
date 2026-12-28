"""Gaussian shocks: the first building block."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtri
from jax.scipy.stats import norm

from ._copulas import check_family, dimension, sample_vine
from ._core import TimeSeries, as_key, grid, is_concrete, match_arg

METHODS = ("classic", "antithetic", "mm", "hybridantimm", "TAG")


def _moment_match(z):
    """Zero mean, unit variance across scenarios, at every date."""
    z = z - z.mean(axis=-1, keepdims=True)
    return z / z.std(axis=-1, ddof=1, keepdims=True)


def _finish(z, method):
    if method in ("antithetic", "hybridantimm"):
        z = jnp.concatenate([z, -z], axis=-1)
    if method in ("mm", "hybridantimm"):
        z = _moment_match(z)
    return z


@partial(jax.jit, static_argnames=("n", "m", "method"))
def _independent(key, n, m, method):
    dtype = jnp.result_type(float)
    if method == "TAG":
        # n equiprobable cells, each represented by its conditional mean,
        # in a fresh random order at every date
        pdf = norm.pdf(ndtri(jnp.linspace(0.0, 1.0, n + 1, dtype=dtype)))
        cells = n * (pdf[:-1] - pdf[1:])
        return jax.random.permutation(
            key, jnp.broadcast_to(cells, (m, n)), axis=1, independent=True
        )
    half = n // 2 if method in ("antithetic", "hybridantimm") else n
    return _finish(jax.random.normal(key, (m, half), dtype), method)


@partial(jax.jit, static_argnames=("n", "m", "method", "family", "type"))
def _vine(key, n, m, method, family, par, par2, type):
    d = dimension(len(family))
    half = n // 2 if method in ("antithetic", "hybridantimm") else n
    w = jax.random.uniform(key, (d, m, half), jnp.result_type(float))
    return _finish(ndtri(sample_vine(w, family, par, par2, type)), method)


def simshocks(n, horizon, frequency="annual", method="classic", family=None,
              par=None, par2=None, type="CVine", start=None, end=None, key=123):
    """Simulate standard Gaussian shocks for risk factors.

    Parameters
    ----------
    n : number of scenarios.
    horizon : time horizon, in years.
    frequency : "annual", "semi-annual", "quarterly", "monthly", "weekly",
        "daily" (or a unique prefix), or a number of periods per year.
    method : "classic", "antithetic", "mm" (moment matching across scenarios),
        "hybridantimm" or "TAG" (stratified, independent shocks only).
    family, par, par2 : pair-copula families and parameters for dependent
        shocks. Scalars describe one pair; ``d*(d-1)/2`` values describe a
        ``d``-dimensional vine.
    type : "CVine" or "DVine".
    start, end : time of the first row (default: one period), last time kept.
    key : integer seed or JAX PRNG key.

    Returns
    -------
    A :class:`TimeSeries` of shape ``(dates, n)``, or a tuple of ``d`` of them
    when a copula is given.
    """
    m, delta = grid(n, horizon, frequency)
    method = match_arg(method, METHODS, "method")
    if type == "RVine":
        raise NotImplementedError("general R-vines are not supported; use 'CVine' or 'DVine'")
    type = match_arg(type, ("CVine", "DVine"), "type")
    if method in ("antithetic", "hybridantimm") and n % 2:
        raise ValueError(f"'n' must be even for method={method!r}")
    if method in ("mm", "hybridantimm") and n < (3 if method == "mm" else 2):
        raise ValueError("too few scenarios for moment matching")
    key = as_key(key, 1)
    first = delta if start is None else float(start)

    def wrap(z):
        out = TimeSeries(z, first, delta)
        return out if end is None else out.window(end=end)

    if family is None and par is None:
        return wrap(_independent(key, n, m, method))
    if family is None or par is None:
        raise ValueError("'family' and 'par' must be given together")
    if method == "TAG":
        raise ValueError("method='TAG' only supports independent shocks")

    family = tuple(int(f) for f in (family if hasattr(family, "__len__") else (family,)))
    par = jnp.atleast_1d(jnp.asarray(par, float))
    par2 = jnp.zeros_like(par) if par2 is None else jnp.atleast_1d(jnp.asarray(par2, float))
    if not par.shape == par2.shape == (len(family),):
        raise ValueError("'family', 'par' and 'par2' must have the same length")
    dimension(len(family))
    if is_concrete(par, par2):
        for f, p1, p2 in zip(family, par.tolist(), par2.tolist()):
            check_family(f, p1, p2)
    return tuple(wrap(z) for z in _vine(key, n, m, method, family, par, par2, type))
