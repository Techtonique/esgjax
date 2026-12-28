"""Statistical checks on simulations. These run eagerly and return NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from scipy import stats

from ._core import TimeSeries, match_arg
from .pricing import esgdiscountfactor


class MCConvergence(NamedTuple):
    n: np.ndarray
    avg_price: np.ndarray
    conf_int: np.ndarray


def esgmccv(r, X, maturity, alpha=0.05, origin=None):
    """Running Monte Carlo price and confidence interval, for 2, 3, ..., N paths."""
    Y = esgdiscountfactor(r, X, origin)
    z = np.asarray(Y.values[Y.index(maturity)], float)
    k = np.arange(1, z.size + 1)
    shift = z.mean()
    c1, c2 = np.cumsum(z - shift), np.cumsum((z - shift) ** 2)
    k, c1, c2 = k[1:], c1[1:], c2[1:]
    sd = np.sqrt(np.maximum(c2 - c1**2 / k, 0) / (k - 1))
    half = stats.t.ppf(1 - alpha / 2, k - 1) * sd / np.sqrt(k)
    avg = shift + c1 / k
    return MCConvergence(k, avg, np.stack([avg - half, avg + half], 1))


@dataclass(frozen=True)
class MartingaleTest:
    """Result of :func:`esgmartingaletest`.

    For "onevsone" the fields are arrays with one entry per tested date.
    """

    method: str
    statistic: Any
    p_value: Any
    df: Any
    alpha: float
    time: Any = None
    mean: Any = None
    conf_int: Any = None
    true_prices: Any = None
    mc_prices: Any = None

    def __str__(self):
        head = f"martingale test ({self.method}), df = {self.df}"
        if self.method != "onevsone":
            return f"{head}\nstatistic = {self.statistic:.4f}, p-value = {self.p_value:.4f}"
        rows = [f"{'time':>8} {'t':>9} {'p-value':>9} {'lower':>11} {'upper':>11}"]
        for t, s, p, (lo, hi) in zip(self.time, self.statistic, self.p_value, self.conf_int):
            rows.append(f"{t:8.3f} {s:9.3f} {p:9.4f} {lo:11.5f} {hi:11.5f}")
        level = f"{100 * (1 - self.alpha):g}% intervals for the mean of D(t)X(t) - p0"
        return "\n".join([head, level, *rows])


def _t_test(x, alpha):
    n = x.shape[-1]
    mean, se = x.mean(-1), x.std(-1, ddof=1) / np.sqrt(n)
    t = mean / se
    half = stats.t.ppf(1 - alpha / 2, n - 1) * se
    return t, 2 * stats.t.sf(np.abs(t), n - 1), mean, np.stack([mean - half, mean + half], -1)


def esgmartingaletest(r, X, p0, alpha=0.05, method="onevsone", origin=None):
    """Test that discounted values keep their initial price ``p0`` on average.

    ``method``:

    * "onevsone": a t-test at each date after the origin (pointwise, with no
      correction for testing many dates);
    * "ratio": a single t-test, across scenarios, on the time average of
      ``D(t) X(t) / p0 - 1``;
    * "trend": F-test that the last increment cannot be predicted linearly from
      the past; needs more scenarios than dates.

    ``p0`` is a scalar or one value per date.
    """
    method = match_arg(method, ("onevsone", "trend", "ratio"), "method")
    D = esgdiscountfactor(r, X, origin)
    t0 = r.start if isinstance(r, TimeSeries) else (X.start if origin is None else origin)
    keep = D.time > t0 + 1e-9
    values = np.asarray(D.values, float)
    truth = np.broadcast_to(np.asarray(p0, float), (len(D),))
    n = values.shape[1]
    if n < 2 or not keep.any():
        raise ValueError("need at least two scenarios and one date after the origin")
    diff = (values - truth[:, None])[keep]

    if method == "ratio":
        t, p, mean, ci = _t_test((diff / truth[keep][:, None]).mean(0), alpha)
        return MartingaleTest(method, float(t), float(p), n - 1, alpha, mean=float(mean), conf_int=ci)

    if method == "trend":
        k = diff.shape[0] - 1
        if k < 1 or n <= k:
            raise ValueError("'trend' needs two dates after the origin and more scenarios than dates")
        y, Z = diff[-1] - diff[-2], diff[:-1].T
        beta, _, rank, _ = np.linalg.lstsq(Z, y, rcond=None)
        fitted = Z @ beta
        rss = np.sum((y - fitted) ** 2)
        F = (np.sum(fitted**2) / rank) / (rss / (n - rank))
        return MartingaleTest(
            method, float(F), float(stats.f.sf(F, rank, n - rank)), (int(rank), int(n - rank)), alpha)

    t, p, mean, ci = _t_test(diff, alpha)
    return MartingaleTest(method, t, p, n - 1, alpha, D.time[keep], mean, ci,
                          truth[keep], values[keep].mean(1))


class CorrelationTest(NamedTuple):
    time: np.ndarray
    estimate: np.ndarray
    conf_int: np.ndarray


def esgcortest(x, alternative="two.sided", method="pearson", conf_level=0.95):
    """Correlation between two sets of shocks at each date.

    ``x`` is a pair of :class:`TimeSeries`. Confidence intervals use Fisher's
    transform and are only available (else NaN) for ``method="pearson"``.
    """
    a, b = x
    alternative = match_arg(alternative, ("two.sided", "less", "greater"), "alternative")
    method = match_arg(method, ("pearson", "kendall", "spearman"), "method")
    if a.shape != b.shape or a.deltat != b.deltat:
        raise ValueError("both series need the same shape and time step")
    fn = {"pearson": stats.pearsonr, "kendall": stats.kendalltau, "spearman": stats.spearmanr}[method]
    av, bv = np.asarray(a.values), np.asarray(b.values)
    est = np.array([fn(u, v)[0] for u, v in zip(av, bv)])
    ci = np.full((len(est), 2), np.nan)
    if method == "pearson" and av.shape[1] > 3:
        q = stats.norm.ppf((1 + conf_level) / 2 if alternative == "two.sided" else conf_level)
        z, half = np.arctanh(est), q / np.sqrt(av.shape[1] - 3)
        ci = np.stack([
            np.full_like(z, -1.0) if alternative == "less" else np.tanh(z - half),
            np.full_like(z, 1.0) if alternative == "greater" else np.tanh(z + half)], 1)
    return CorrelationTest(a.time, est, ci)
