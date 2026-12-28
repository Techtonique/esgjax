import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, stats

import esgjax as eg
from esgjax._copulas import hfunc, hinv, sample_vine


@pytest.mark.parametrize("method", ["classic", "antithetic", "mm", "hybridantimm", "TAG"])
def test_standard_normal(method):
    z = eg.simshocks(20000, 2, "quarterly", method=method)
    assert z.shape == (8, 20000) and z.start == 0.25
    v = np.asarray(z)
    assert np.abs(v.mean(1)).max() < 0.03
    assert np.abs(v.std(1) - 1).max() < 0.03
    assert np.abs(np.corrcoef(v) - np.eye(8)).max() < 0.05
    if method != "classic":
        assert np.abs(v.mean(1)).max() < 1e-10


def test_antithetic_layout_and_prefix_matching():
    z = eg.simshocks(10, 1, "quart", method="anti").values
    np.testing.assert_allclose(z[:, :5], -z[:, 5:])


def test_moment_matching_keeps_terminal_variance():
    w = eg.simshocks(20000, 5, "quarterly", method="mm").values.sum(0)
    assert float(w.var()) == pytest.approx(20, rel=0.05)


CASES = [(1, 0.6, 0), (1, -0.6, 0), (2, 0.5, 4), (3, 2.0, 0), (4, 1.8, 0), (5, 5.0, 0),
         (5, -5.0, 0), (6, 2.5, 0), (13, 2.0, 0), (14, 1.8, 0), (16, 2.5, 0),
         (23, -2.0, 0), (24, -1.8, 0), (26, -2.5, 0), (33, -2.0, 0), (34, -1.8, 0), (36, -2.5, 0)]


def theoretical_tau(fam, th):
    base, sign = fam % 10, -1 if fam // 10 in (2, 3) else 1
    th = th * sign
    if base in (1, 2):
        tau = 2 / np.pi * np.arcsin(th)
    elif base == 3:
        tau = th / (th + 2)
    elif base == 4:
        tau = 1 - 1 / th
    elif base == 5:
        d = integrate.quad(lambda t: t / np.expm1(t), 0, abs(th))[0] / abs(th)
        tau = np.sign(th) * (1 - 4 / abs(th) * (1 - d))
    else:
        k = np.arange(1, 100000)
        tau = 1 - 4 * np.sum(1 / (k * (th * k + 2) * (th * (k - 1) + 2)))
    return sign * tau


@pytest.mark.parametrize("fam,p1,p2", CASES)
def test_pair_copula_tau_and_margins(fam, p1, p2):
    x, y = (np.asarray(s).ravel() for s in
            eg.simshocks(20000, 1, family=fam, par=p1, par2=p2))
    assert stats.kendalltau(x, y)[0] == pytest.approx(theoretical_tau(fam, p1), abs=0.02)
    assert stats.kstest(x, "norm").pvalue > 1e-3
    assert stats.kstest(y, "norm").pvalue > 1e-3


@pytest.mark.parametrize("fam,p1,p2", CASES)
@pytest.mark.parametrize("first", [True, False])
def test_h_inverse(fam, p1, p2, first):
    u, v = jax.random.uniform(jax.random.key(0), (2, 500), minval=0.01, maxval=0.99)
    p = hfunc(fam, u, v, p1, p2, first)
    inside = (p > 1e-9) & (p < 1 - 1e-9)
    np.testing.assert_allclose(jnp.where(inside, hinv(fam, p, v, p1, p2, first), u), u, atol=1e-5)


def test_clayton_tail_directions():
    def low_low(fam, par):
        x, y = (np.asarray(s).ravel() for s in eg.simshocks(20000, 1, family=fam, par=par))
        q = stats.norm.ppf(0.02)
        return [np.mean((a * x < q) & (b * y < q)) / 0.02
                for a, b in ((1, 1), (-1, -1), (-1, 1), (1, -1))]
    # Clayton lower tail dependence is 2^(-1/theta) = 0.71
    assert low_low(3, 2.0)[0] == pytest.approx(0.71, abs=0.06)
    assert low_low(13, 2.0)[1] == pytest.approx(0.71, abs=0.06)
    assert low_low(23, -2.0)[2] == pytest.approx(0.71, abs=0.06)
    assert low_low(33, -2.0)[3] == pytest.approx(0.71, abs=0.06)


def test_gaussian_vines_recover_partial_correlations():
    def corr(type, par):
        s = eg.simshocks(100000, 1, family=[1] * 6, par=par, type=type)
        return np.corrcoef(np.stack([np.asarray(x).ravel() for x in s]))

    def partial(C, i, j, given):
        idx = [i, j, *given]
        P = np.linalg.inv(C[np.ix_(idx, idx)])
        return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])

    par = [0.6, -0.4, 0.3, 0.5, -0.2, 0.4]
    c_pairs = [(0, 1, []), (0, 2, []), (0, 3, []), (1, 2, [0]), (1, 3, [0]), (2, 3, [0, 1])]
    d_pairs = [(0, 1, []), (1, 2, []), (2, 3, []), (0, 2, [1]), (1, 3, [2]), (0, 3, [1, 2])]
    for type, pairs in (("CVine", c_pairs), ("DVine", d_pairs)):
        C = corr(type, par)
        for (i, j, g), rho in zip(pairs, par):
            assert partial(C, i, j, g) == pytest.approx(rho, abs=0.015)


@pytest.mark.parametrize("fam,p1,p2", [c for c in CASES if c[0] in (1, 2, 3, 4, 5, 6, 24)])
def test_copula_gradient(fam, p1, p2):
    w = jnp.array([[0.3, 0.8, 0.55], [0.6, 0.25, 0.9]])

    def f(p):
        return sample_vine(w, (fam,), [p], [p2], "CVine")[1].sum()

    fd = (f(p1 + 1e-4) - f(p1 - 1e-4)) / 2e-4
    assert float(jax.grad(f)(p1)) == pytest.approx(float(fd), rel=1e-3)


def test_errors():
    with pytest.raises(ValueError):
        eg.simshocks(11, 1, method="antithetic")
    with pytest.raises(ValueError):
        eg.simshocks(10, 1, family=3, par=-1.0)
    with pytest.raises(ValueError):
        eg.simshocks(10, 1, family=[1, 1], par=[0.1, 0.1])
    with pytest.raises(NotImplementedError):
        eg.simshocks(10, 1, family=1, par=0.1, type="RVine")
