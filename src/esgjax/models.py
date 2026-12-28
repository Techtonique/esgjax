"""Composite models. Each is a few lines of the building blocks."""

import warnings
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ._core import TimeSeries, as_key, grid, is_concrete
from .curves import _discount_curve, esgfwdrates
from .diffusions import simdiff
from .shocks import simshocks

MATURITIES = tuple(range(1, 31))
ZERO_RATES = (
    0.01422, 0.01309, 0.01380, 0.01549, 0.01747, 0.01940, 0.02104, 0.02236,
    0.02348, 0.02446, 0.02535, 0.02614, 0.02679, 0.02727, 0.02760, 0.02779,
    0.02787, 0.02786, 0.02776, 0.02762, 0.02745, 0.02727, 0.02707, 0.02686,
    0.02663, 0.02640, 0.02618, 0.02597, 0.02578, 0.02563)


def rsvjd(n=10, horizon=5, freq="daily", S0=100.0, V0=0.04, r0=0.02, kappa=5.0,
          theta=0.04, volvol=0.5, rho=-0.7, lambda_=0.1, mu_J=0.0, sigma_J=0.1,
          method="antithetic", start=None, key=123):
    """Stochastic volatility with lognormal jumps (Bates).

    ``V0``, ``theta`` are *variances*; ``mu_J`` is the mean relative jump size,
    compensated in the drift. ``r0`` is a constant or a simulated short-rate
    path. ``method`` is passed to :func:`simshocks`.
    """
    if is_concrete(kappa, theta, volvol) and 2 * kappa * theta < volvol**2:
        warnings.warn("Feller condition 2*kappa*theta >= volvol^2 violated; "
                      "the variance may hit zero", stacklevel=2)
    k1, k2, k3 = jax.random.split(as_key(key, 3), 3)
    eps_v, eps_s = simshocks(n, horizon, freq, method=method, family=1, par=rho, key=k1)
    variance = simdiff(n, horizon, freq, model="CIR", x0=V0, theta1=kappa * theta,
                       theta2=kappa, theta3=volvol, eps=eps_v, key=k2)
    r0 = r0.values if isinstance(r0, TimeSeries) else r0
    # the variance can underflow to 0, where sqrt has no finite gradient
    volatility = variance.map(lambda v: jnp.sqrt(jnp.maximum(v, 1e-14)))
    return simdiff(n, horizon, freq, model="GBM", x0=S0, theta1=r0 - lambda_ * mu_J,
                   theta2=volatility, lambda_=lambda_, mu_z=mu_J, sigma_z=sigma_J,
                   eps=eps_s, start=start, key=k3)


def _g2_factors(n, horizon, freq, a, b, sigma, eta, rho, method, key):
    k1, k2, k3 = jax.random.split(as_key(key, 4), 3)
    e1, e2 = simshocks(n, horizon, freq, method=method, family=1, par=rho, key=k1)
    x = simdiff(n, horizon, freq, model="OU", x0=0.0, theta1=0.0, theta2=a,
                theta3=sigma, eps=e1, key=k2)
    y = simdiff(n, horizon, freq, model="OU", x0=0.0, theta1=0.0, theta2=b,
                theta3=eta, eps=e2, key=k3)
    return x, y


def rg2plus(n=10, horizon=5, freq="semi-annual", u=MATURITIES, txZC=ZERO_RATES,
            a=0.5, b=0.3541203, sigma=0.09416266, eta=0.08439934, rho=-0.99855687,
            methodyc="fmm", method="classic", start=None, key=123):
    """Short rates from the G2++ model, fitted to the zero curve ``(u, txZC)``.

    ``txZC`` are continuously compounded. ``methodyc`` is the curve method, see
    :func:`esgfwdrates`.
    """
    x, y = _g2_factors(n, horizon, freq, a, b, sigma, eta, rho, method, key)
    fwd = esgfwdrates(u, txZC, 1, horizon, freq, methodyc, compounding="continuous")
    A = sigma * -jnp.expm1(-a * x.time) / a
    B = eta * -jnp.expm1(-b * x.time) / b
    phi = fwd.values + (0.5 * A**2 + 0.5 * B**2 + rho * A * B)[:, None]
    return TimeSeries(x.values + y.values + phi, 0.0 if start is None else float(start), x.deltat)


def _g2_variance(tau, a, b, sigma, eta, rho):
    """Variance of the integrated factors over a period ``tau`` (Brigo-Mercurio 4.10)."""
    def own(k, s):
        return (s / k) ** 2 * (tau + 2 / k * jnp.exp(-k * tau)
                               - jnp.exp(-2 * k * tau) / (2 * k) - 1.5 / k)

    cross = tau + jnp.expm1(-a * tau) / a + jnp.expm1(-b * tau) / b \
        - jnp.expm1(-(a + b) * tau) / (a + b)
    return own(a, sigma) + own(b, eta) + 2 * rho * sigma * eta / (a * b) * cross


def rpriceg2plus(n=10, horizon=5, freq="semi-annual", u=MATURITIES, txZC=ZERO_RATES,
                 a=0.5, b=0.3541203, sigma=0.09416266, eta=0.08439934,
                 rho=-0.99855687, maturities=(5, 7, 10), methodyc="fmm",
                 method="classic", start=None, key=123):
    """Zero-coupon bond prices ``P(t, T)`` in G2++, as ``{T: TimeSeries}``.

    With equal arguments and key, these are the bond prices along the
    short-rate paths of :func:`rg2plus`. Prices are 1 from ``T`` onwards.
    """
    x, y = _g2_factors(n, horizon, freq, a, b, sigma, eta, rho, method, key)
    t = jnp.asarray(x.time)
    args = (a, b, sigma, eta, rho)
    P0t = _discount_curve(u, txZC, x.time, methodyc, "continuous")
    out = {}
    for T in maturities:
        tau = jnp.maximum(T - t, 0.0)
        P0T = _discount_curve(u, txZC, [float(T)], methodyc, "continuous")[0]
        A = 0.5 * (_g2_variance(tau, *args) - _g2_variance(jnp.asarray(float(T)), *args)
                   + _g2_variance(t, *args))
        M = (-jnp.expm1(-a * tau) / a)[:, None] * x.values \
            + (-jnp.expm1(-b * tau) / b)[:, None] * y.values
        price = (P0T / P0t * jnp.exp(A))[:, None] * jnp.exp(-M)
        price = jnp.where((tau > 1e-9)[:, None], price, 1.0)
        out[T] = TimeSeries(price, 0.0 if start is None else float(start), x.deltat)
    return out


class RatesAndStock(NamedTuple):
    short_rates: TimeSeries
    stock_prices: TimeSeries


def rsvjdg2plus(n=10, horizon=5, freq="quarterly", S0=100.0, rho_stock_vol=-0.7,
                rho_g2plus=-0.99855687, start=None, key=123, g2plus=None, svjd=None):
    """Bates stock prices whose drift is a G2++ short rate.

    ``g2plus`` and ``svjd`` are optional dicts of further arguments for
    :func:`rg2plus` and :func:`rsvjd`.
    """
    grid(n, horizon, freq)
    k1, k2 = jax.random.split(as_key(key, 5))
    rates = rg2plus(n=n, horizon=horizon, freq=freq, rho=rho_g2plus, start=start,
                    key=k1, **(g2plus or {}))
    stock = rsvjd(n=n, horizon=horizon, freq=freq, S0=S0, r0=rates, rho=rho_stock_vol,
                  start=start, key=k2, **(svjd or {}))
    return RatesAndStock(rates, stock)
