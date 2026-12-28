import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

import esgjax as eg

N = 100000


def test_ou_moments():
    a, b, s, x0, T = 0.06, 1.5, 0.02, 0.01, 2
    x = np.asarray(eg.simdiff(N, T, "quarterly", "OU", x0, a, b, s))[-1]
    assert x.mean() == pytest.approx(x0 * np.exp(-b * T) + a / b * (1 - np.exp(-b * T)), abs=2e-4)
    assert x.std() == pytest.approx(s * np.sqrt((1 - np.exp(-2 * b * T)) / (2 * b)), rel=0.01)


def test_ou_without_mean_reversion_is_drifted_brownian_motion():
    x = np.asarray(eg.simdiff(N, 1, "quarterly", "OU", 1.0, 0.5, 0.0, 0.2))[-1]
    assert x.mean() == pytest.approx(1.5, abs=3e-3)
    assert x.std() == pytest.approx(0.2, rel=0.01)


@pytest.mark.parametrize("sigma", [0.3, 0.9])  # d > 1 and d < 1
def test_cir_distribution(sigma):
    k, th, x0, T = 1.2, 0.04, 0.06, 1
    x = np.asarray(eg.simdiff(20000, T, "quarterly", "CIR", x0, k * th, k, sigma))
    assert x.min() >= 0
    e = np.exp(-k * T)
    c = sigma**2 * (1 - e) / (4 * k)
    law = stats.ncx2(4 * k * th / sigma**2, x0 * e / c, scale=c)
    assert stats.kstest(x[-1], law.cdf).pvalue > 1e-3


def test_gbm_terminal_law():
    x = np.asarray(eg.simdiff(N, 1, "monthly", "GBM", 100.0, 0.03, 0.2))
    assert (x[0] == 100).all()
    law = stats.norm(np.log(100) + 0.03 - 0.02, 0.2)
    assert stats.kstest(np.log(x[-1]), law.cdf).pvalue > 1e-3


def test_jump_moments():
    lam, mu, s, sig = 0.8, -0.1, 0.15, 0.1
    x = np.log(np.asarray(eg.simdiff(N, 1, "monthly", "GBM", 1.0, 0.0, sig,
                                     lambda_=lam, mu_z=mu, sigma_z=s))[-1])
    m = np.log1p(mu) - s**2 / 2
    assert x.mean() == pytest.approx(-sig**2 / 2 + lam * m, abs=3e-3)
    assert x.var() == pytest.approx(sig**2 + lam * (m**2 + s**2), rel=0.03)

    p, up, dn = 0.3, 0.1, 0.2
    x = np.log(np.asarray(eg.simdiff(N, 1, "monthly", "GBM", 1.0, 0.0, sig,
                                     lambda_=lam, p=p, eta_up=up, eta_down=dn))[-1])
    assert x.mean() == pytest.approx(-sig**2 / 2 + lam * (p * up - (1 - p) * dn), abs=4e-3)
    assert x.var() == pytest.approx(sig**2 + 2 * lam * (p * up**2 + (1 - p) * dn**2), rel=0.04)


def test_equal_seeds_give_independent_shocks_and_transitions():
    # in CIR the chi-square part must not be driven by the user's shocks
    eps = eg.simshocks(50000, 1, key=7)
    x = eg.simdiff(50000, 1, model="CIR", x0=0.0, theta1=0.2, theta2=1.0, theta3=0.2, eps=eps, key=7)
    chi2 = np.asarray(x)[1] / (0.04 * (1 - np.exp(-1)) / 4) - np.asarray(eps)[0] ** 2
    assert abs(np.corrcoef(chi2, np.asarray(eps)[0])[0, 1]) < 0.02
    assert chi2.mean() == pytest.approx(19, rel=0.01)


def test_greeks_by_autodiff():
    S0, K, r, sig, T = 100.0, 105.0, 0.03, 0.2, 1
    eps = eg.simshocks(200000, T, "quarterly", method="hybridantimm")

    def price(S0, sig, r):
        X = eg.simdiff(200000, T, "quarterly", "GBM", S0, r, sig, eps=eps)
        return eg.esgmcprices(r, X.map(lambda v: jnp.maximum(v - K, 0)), maturity=T)

    d1 = (np.log(S0 / K) + (r + sig**2 / 2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    value, (delta, vega, rho) = jax.jit(jax.value_and_grad(price, (0, 1, 2)))(S0, sig, r)
    bs = S0 * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
    assert float(value) == pytest.approx(bs, rel=0.01)
    assert float(delta) == pytest.approx(stats.norm.cdf(d1), rel=0.01)
    assert float(vega) == pytest.approx(S0 * np.sqrt(T) * stats.norm.pdf(d1), rel=0.02)
    assert float(rho) == pytest.approx(K * T * np.exp(-r * T) * stats.norm.cdf(d2), rel=0.01)


def test_ou_gradient_matches_finite_differences():
    args = jnp.array([0.03, 0.06, 1.5, 0.02])

    def f(a):
        return eg.simdiff(50, 2, "quarterly", "OU", *a).values[-1].mean()
    g = jax.grad(f)(args)
    for i in range(4):
        h = 1e-5 * jnp.eye(4)[i]
        assert float(g[i]) == pytest.approx(float((f(args + h) - f(args - h)) / 2e-5), rel=1e-5)


def test_cir_gradient_matches_the_derivative_of_the_mean():
    x0, a, b, s, T = 0.04, 0.06, 1.5, 0.2, 2

    def f(q):
        return eg.simdiff(N, T, "quarterly", "CIR", *q).values[-1].mean()

    def mean(q):
        return q[0] * jnp.exp(-q[2] * T) + q[1] / q[2] * (1 - jnp.exp(-q[2] * T))
    q = jnp.array([x0, a, b, s])
    np.testing.assert_allclose(jax.grad(f)(q), jax.grad(mean)(q), rtol=0.02, atol=2e-3)


def test_vmap_over_parameters_matches_loop():
    vols = jnp.array([0.1, 0.2, 0.3])

    def f(s):
        return eg.simdiff(10, 1, "monthly", "GBM", 100.0, 0.02, s)
    batch = jax.vmap(f)(vols)
    np.testing.assert_allclose(batch.values[1], f(0.2).values)


def test_errors():
    with pytest.raises(ValueError):
        eg.simdiff(10, 1, model="OU", x0=0.0, theta1=0.0, theta2=1.0)
    with pytest.raises(ValueError):
        eg.simdiff(10, 1, x0=1.0, theta1=0.0, theta2=0.1, lambda_=0.1)
    with pytest.raises(ValueError):
        eg.simdiff(10, 1, x0=1.0, theta1=0.0, theta2=0.1, eps=jnp.zeros((2, 10)))
    with pytest.raises(ValueError):
        eg.simdiff(10, 1, x0=1.0, theta1=0.0, theta2=jnp.zeros((5, 10)))
