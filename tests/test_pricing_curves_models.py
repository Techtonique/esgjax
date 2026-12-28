import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import interpolate, stats

import esgjax as eg
from esgjax.models import MATURITIES, ZERO_RATES

U, Y = np.array(MATURITIES, float), np.array(ZERO_RATES)


def test_discounting_conventions():
    X = eg.TimeSeries(jnp.ones((5, 2)), 0.0, 0.5)
    np.testing.assert_allclose(eg.esgdiscountfactor(0.1, X)[:, 0], np.exp(-0.1 * X.time))
    path = eg.TimeSeries(jnp.arange(5.0)[:, None] * jnp.ones(2), 0.0, 0.5)
    D = eg.esgdiscountfactor(path, X)[:, 0]
    np.testing.assert_allclose(D, np.exp(-0.5 * np.array([0, 0, 1, 3, 6])))
    coarse = eg.TimeSeries(jnp.ones((2, 2)), 1.0, 1.0)
    np.testing.assert_allclose(eg.esgdiscountfactor(path, coarse)[:, 0], np.exp([-0.5, -3.0]))
    assert float(eg.esgdiscountfactor(0.05, 100.0)) == pytest.approx(100 * np.exp(-0.05))
    late = eg.TimeSeries(jnp.ones((2, 2)), 1.0, 1.0)
    np.testing.assert_allclose(eg.esgdiscountfactor(0.1, late, origin=0)[:, 0], np.exp([-0.1, -0.2]))


def test_returns():
    x = eg.TimeSeries(jnp.array([[100.0], [110.0], [99.0]]), 0.0, 1.0)
    r = eg.calculatereturns(x)
    np.testing.assert_allclose(r[:, 0], [0.1, -0.1])
    assert r.start == 1.0
    np.testing.assert_allclose(eg.calculatereturns(x, "log")[:, 0], np.log([1.1, 0.9]))


@pytest.mark.parametrize("method", ["onevsone", "ratio", "trend"])
def test_martingale_tests_have_the_right_size_and_power(method):
    def pvalues(drift):
        out = []
        for seed in range(200):
            X = eg.simdiff(500, 2, "semi", "GBM", 100.0, drift, 0.15, key=seed)
            p = eg.esgmartingaletest(0.03, X, 100.0, method=method).p_value
            out.append(np.atleast_1d(p)[-1])
        return np.array(out)

    assert 0.01 < np.mean(pvalues(0.03) < 0.05) < 0.10
    if method != "trend":  # "trend" looks for predictability, not drift
        assert np.mean(pvalues(0.06) < 0.05) > 0.9


def test_convergence_and_correlation():
    X = eg.simdiff(300, 1, "quarterly", "GBM", 100.0, 0.03, 0.2)
    cv = eg.esgmccv(0.03, X, 1)
    z = np.asarray(eg.esgdiscountfactor(0.03, X))[-1][:50]
    ref = stats.ttest_1samp(z, 0).confidence_interval()
    i = list(cv.n).index(50)
    assert cv.avg_price[i] == pytest.approx(z.mean())
    np.testing.assert_allclose(cv.conf_int[i], [ref.low, ref.high])

    pair = eg.simshocks(500, 1, "quarterly", family=1, par=0.4)
    ct = eg.esgcortest(pair)
    ref = stats.pearsonr(np.asarray(pair[0])[0], np.asarray(pair[1])[0]).confidence_interval()
    np.testing.assert_allclose(ct.conf_int[0], [ref.low, ref.high])


@pytest.mark.parametrize("compounding", ["simple", "continuous"])
@pytest.mark.parametrize("method", ["fmm", "natural", "monoH.FC", "hyman", "HCSPL", "SW"])
def test_exact_methods_reprice_inputs(method, compounding):
    c = eg.ycinter(yM=Y, matsin=U, matsout=U, method=method, compounding=compounding)
    np.testing.assert_allclose(c.rates, Y, atol=1e-9)
    np.testing.assert_allclose(c.residuals, 0, atol=1e-9)


def test_splines_against_scipy():
    x = np.insert(U, 0, 0.0)
    p = np.insert(np.exp(-Y * U), 0, 1.0)
    t = np.linspace(0.1, 30, 77)

    def ours(m):
        return eg.ycinter(p=p[1:], matsin=U, matsout=t, method=m)
    ref = interpolate.CubicSpline(x, p, bc_type="natural")
    np.testing.assert_allclose(ours("natural").prices, ref(t), atol=1e-12)
    np.testing.assert_allclose(ours("natural").forwards, -ref(t, 1) / ref(t), atol=1e-10)
    # a cubic is reproduced exactly by the fmm end conditions
    q = 1 - 0.02 * x + 1e-4 * x**2 - 1e-6 * x**3
    c = eg.ycinter(p=q[1:], matsin=U, matsout=t, method="fmm").prices
    np.testing.assert_allclose(c, 1 - 0.02 * t + 1e-4 * t**2 - 1e-6 * t**3, atol=1e-12)
    for m in ("hyman", "monoH.FC"):
        assert (np.diff(ours(m).prices) < 0).all()


def test_nelson_siegel_and_svensson_recover_their_own_curves():
    def ns(t, b0, b1, b2, l1, b3=0.0, l2=1.0):
        a, c = (1 - np.exp(-t / l1)) / (t / l1), (1 - np.exp(-t / l2)) / (t / l2)
        return b0 + b1 * a + b2 * (a - np.exp(-t / l1)) + b3 * (c - np.exp(-t / l2))
    y = ns(U, 0.03, -0.02, 0.01, 1.7)
    c = eg.ycinter(yM=y, matsin=U, matsout=[2.5], method="NS")
    np.testing.assert_allclose(c.coefficients, [0.03, -0.02, 0.01, 1.7], atol=1e-5)
    y = ns(U, 0.03, -0.02, 0.01, 1.2, 0.015, 4.5)
    c = eg.ycinter(yM=y, matsin=U, matsout=[2.5], method="SV")
    assert np.abs(c.residuals).max() < 1e-6


def test_extrapolation_reaches_ufr():
    t = np.arange(1.0, 121)
    for m in ("SW", "NS", "SV"):
        c = eg.ycextra(yM=Y, matsin=U, matsout=t, method=m, UFR=0.042, T_UFR=40,
                       compounding="continuous")
        at = 69 if m == "SW" else -1
        assert float(c.forwards[at]) == pytest.approx(0.042, abs=3.1e-4)
    sw = eg.ycextra(yM=Y, matsin=U, matsout=U, method="SW", UFR=0.042, T_UFR=40)
    np.testing.assert_allclose(sw.rates, Y, atol=1e-8)


@pytest.mark.parametrize("compounding", ["simple", "continuous"])
@pytest.mark.parametrize("horizon", [10, 30])
def test_forward_rates_rebuild_the_curve(compounding, horizon):
    f = np.asarray(eg.esgfwdrates(U, Y, 3, horizon, "quarterly", compounding=compounding))
    assert f.shape == (4 * horizon + 1, 3)
    steps = f[:-1, 0]
    growth = np.prod(1 + steps / 4) if compounding == "simple" else np.exp(steps.sum() / 4)
    y = Y[horizon - 1]
    P = 1 / (1 + y * horizon) if compounding == "simple" else np.exp(-y * horizon)
    assert 1 / growth == pytest.approx(P, rel=1e-9)


def test_bates_martingale_and_variance():
    X = eg.rsvjd(n=100000, horizon=1, freq="weekly", r0=0.03, lambda_=0.5, mu_J=-0.1, sigma_J=0.1)
    res = eg.esgmartingaletest(0.03, X, 100.0)
    assert np.abs(res.statistic).max() < 4
    # E[log S] = log S0 + r - lam*mu - V/2 + lam*(log(1+mu) - s^2/2), as V0 = theta
    expect = 0.03 + 0.05 - 0.02 + 0.5 * (np.log(0.9) - 0.005)
    assert np.log(np.asarray(X)[-1] / 100).mean() == pytest.approx(expect, abs=3e-3)


def test_g2plus_reprices_the_curve_and_its_bonds():
    kw = dict(n=20000, horizon=5, freq="monthly", rho=-0.5, sigma=0.01, eta=0.012,
              method="antithetic")
    r = eg.rg2plus(**kw)
    P = np.exp(-Y * U)
    D = eg.esgmcprices(r, 1.0)
    for T in (1, 3, 5):
        assert float(D[D.index(T)]) == pytest.approx(P[T - 1], rel=1.5e-3)
    bonds = eg.rpriceg2plus(maturities=(3, 10, 20), **kw)
    for T, bond in bonds.items():
        assert float(bond[0, 0]) == pytest.approx(P[T - 1], rel=1e-9)
        for t in (1, 2):
            disc = eg.esgmcprices(r, bond, maturity=t)
            assert float(disc) == pytest.approx(P[T - 1], rel=3e-3)
    assert (np.asarray(bonds[3])[36:] == 1).all()


def test_bond_price_is_the_conditional_expectation():
    # nested check of the sign of V(t,T): averages over many paths from t=0
    # of the bond price at t must include exactly the right convexity
    kw = dict(n=200000, horizon=2, freq="semi", rho=0.3, sigma=0.05, eta=0.04, a=0.3, b=0.2)
    x = eg.rpriceg2plus(maturities=(10,), **kw)[10]
    r = eg.rg2plus(**{**kw, "freq": 100})
    fine = eg.rpriceg2plus(maturities=(10,), **{**kw, "freq": 100})[10]
    assert float(eg.esgmcprices(r, fine, maturity=2)) == pytest.approx(np.exp(-Y[9] * 10), rel=0.01)
    assert float(x[-1].mean()) == pytest.approx(float(fine[-1].mean()), rel=0.01)


def test_stock_with_stochastic_rates_is_a_martingale():
    out = eg.rsvjdg2plus(n=50000, horizon=3, freq="quarterly")
    res = eg.esgmartingaletest(out.short_rates, out.stock_prices, 100.0)
    assert np.abs(res.statistic).max() < 4


def test_synthetic_paths():
    d = eg.generate_diverse_sv_paths(500, 252)
    assert d.paths.returns.shape == (252, 500)
    assert np.isfinite(d.paths.returns).all() and (d.paths.variance >= 0).all()
    assert set(np.unique(d.paths.regime)) == {0, 1}
    s = eg.generate_synthetic_returns(200000, jump_size_dist="exponential", noise_dist="student_t")
    assert np.asarray(s.regime).mean() == pytest.approx(0.25, abs=0.03)
    x = eg.generate_svjd(200, 1, "weekly")
    assert x.shape == (52, 200) and np.isfinite(x.values).all()


def test_timeseries_and_plots():
    X = eg.simdiff(50, 5, "quarterly", x0=100.0, theta1=0.03, theta2=0.1, start=2000, end=2003)
    assert X.end == 2003 and X.shape == (13, 50)
    assert X.window(2001, 2002).shape == (5, 50)
    Z = 1 - (2 * X + X / 2)
    np.testing.assert_allclose(Z.values, 1 - 2.5 * X.values)
    with pytest.raises(ValueError):
        X + X.window(2001)
    assert isinstance(jax.jit(lambda s: s * 2)(X), eg.TimeSeries)
    pair = eg.simshocks(50, 1, "quarterly", family=1, par=0.5)
    eg.esgplotbands(X)
    eg.esgplotts(X)
    eg.esgplotshocks(pair, pair)
    eg.esgplotbands(eg.esgcortest(pair))
    eg.esgplotbands(eg.esgmccv(0.03, X, 2002))
    res = eg.esgmartingaletest(0.03, X, 100.0)
    eg.esgplotbands(res)
    assert "p-value" in str(res)


def test_curve_gradient():
    def f(y, m):
        return eg.ycinter(yM=y, matsin=U, matsout=[12.5], method=m).rates[0]
    for m in ("hyman", "SW", "NS"):
        y = jnp.asarray(Y)
        g = jax.grad(f)(y, m)
        h = 1e-6 * jnp.eye(30)[11]
        fd = (f(y + h, m) - f(y - h, m)) / 2e-6
        assert float(g[11]) == pytest.approx(float(fd), rel=0.05), m
