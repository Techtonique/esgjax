"""Pair copulas (h-functions and inverses) and C-/D-vine sampling.

Family codes follow VineCopula: 0 independence, 1 Gaussian, 2 Student t,
3 Clayton, 4 Gumbel, 5 Frank, 6 Joe; 13/14/16 are the survival (180 degree)
versions, 23/24/26 and 33/34/36 the 90 and 270 degree rotations, whose
parameter is negative.
"""

import jax
import jax.numpy as jnp
from jax.scipy.special import betainc, gammaln, ndtr, ndtri

BASE = (0, 1, 2, 3, 4, 5, 6)
ROTATED = tuple(r + f for r in (10, 20, 30) for f in (3, 4, 6))
FAMILIES = BASE + ROTATED


def _clip(u):
    eps = jnp.finfo(u.dtype).eps
    return jnp.clip(u, eps, 1 - eps)


def _solve(cdf, pdf, p, lo, hi, iters):
    """Invert an increasing ``cdf`` by bisection.

    The closing Newton step runs from a constant, so derivatives with respect
    to ``p`` and to anything ``cdf`` closes over follow the implicit function
    theorem rather than being lost in the bisection.
    """
    lo, hi = jnp.full_like(p, lo), jnp.full_like(p, hi)

    def body(_, b):
        mid = 0.5 * (b[0] + b[1])
        below = cdf(mid) < p
        return jnp.where(below, mid, b[0]), jnp.where(below, b[1], mid)

    lo, hi = jax.lax.stop_gradient(jax.lax.fori_loop(0, iters, body, (lo, hi)))
    x = 0.5 * (lo + hi)
    slope = jax.lax.stop_gradient(pdf(x))
    ok = jnp.isfinite(slope) & (slope > 1e-12)
    step = jnp.where(ok, (cdf(x) - p) / jnp.where(ok, slope, 1.0), 0.0)
    return x - step


def _t_pdf(x, nu):
    logc = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * jnp.log(nu * jnp.pi)
    return jnp.exp(logc - (nu + 1) / 2 * jnp.log1p(x**2 / nu))


def _t_cdf(x, nu):
    tail = 0.5 * betainc(nu / 2, 0.5, nu / (nu + x**2))
    return jnp.where(x > 0, 1 - tail, tail)


def _t_ppf(p, nu):
    # solve on asinh(x): the quantile can be huge for small nu
    return jnp.sinh(
        _solve(
            lambda s: _t_cdf(jnp.sinh(s), nu),
            lambda s: _t_pdf(jnp.sinh(s), nu) * jnp.cosh(s),
            p, -40.0, 40.0, 60,
        )
    )


# --- h(u | v) = dC(u, v)/dv for the exchangeable base families --------------


def _h_base(fam, u, v, th, nu):
    if fam == 0:
        return u
    if fam == 1:
        return ndtr((ndtri(u) - th * ndtri(v)) / jnp.sqrt(1 - th**2))
    if fam == 2:
        x, y = _t_ppf(u, nu), _t_ppf(v, nu)
        scale = jnp.sqrt((nu + y**2) * (1 - th**2) / (nu + 1))
        return _t_cdf((x - th * y) / scale, nu + 1)
    if fam == 3:
        # scaled by v^-theta to stay finite in the tails
        return (1 + (v / u) ** th - v**th) ** (-1 - 1 / th)
    if fam == 4:
        x, y = -jnp.log(u), -jnp.log(v)
        s = x**th + y**th
        return jnp.exp(-(s ** (1 / th))) * s ** (1 / th - 1) * y ** (th - 1) / v
    if fam == 5:
        a, b, g = jnp.expm1(-th * u), jnp.expm1(-th * v), jnp.expm1(-th)
        return (b + 1) * a / (g + a * b)
    a, b = (1 - u) ** th, (1 - v) ** th  # Joe
    return (a + b - a * b) ** (1 / th - 1) * (1 - v) ** (th - 1) * (1 - a)


def _hinv_base(fam, p, v, th, nu):
    if fam == 0:
        return p
    if fam == 1:
        return ndtr(ndtri(p) * jnp.sqrt(1 - th**2) + th * ndtri(v))
    if fam == 2:
        y = _t_ppf(v, nu)
        scale = jnp.sqrt((nu + y**2) * (1 - th**2) / (nu + 1))
        return _t_cdf(_t_ppf(p, nu + 1) * scale + th * y, nu)
    if fam == 3:
        return v * (p ** (-th / (1 + th)) - 1 + v**th) ** (-1 / th)
    if fam == 5:
        g, evt = jnp.expm1(-th), jnp.exp(-th * v)
        return -jnp.log1p(p * g / (evt * (1 - p) + p)) / th

    def cdf(u):
        return _h_base(fam, u, v, th, nu)

    def pdf(u):
        return jax.jvp(cdf, (u,), (jnp.ones_like(u),))[1]

    eps = jnp.finfo(p.dtype).eps
    return _solve(cdf, pdf, p, eps, 1 - eps, 52)


def _rotated(fn, fam, u, v, th, nu, v_is_first):
    base, rot = fam % 10, fam // 10
    # 90: first argument reflected; 270: second; 180: both
    flip_first, flip_second = rot in (1, 2), rot in (1, 3)
    flip_v, flip_u = (flip_first, flip_second) if v_is_first else (flip_second, flip_first)
    if rot in (2, 3):
        th = -th
    v = 1 - v if flip_v else v
    out = fn(base, _clip(1 - u if flip_u else u), _clip(v), th, nu)
    return _clip(1 - out if flip_u else out)


def hfunc(fam, u, v, par, par2=0.0, v_is_first=False):
    """Conditional distribution of ``u`` given ``v``."""
    return _rotated(_h_base, fam, u, v, par, par2, v_is_first)


def hinv(fam, p, v, par, par2=0.0, v_is_first=False):
    """Inverse of :func:`hfunc` in its first argument."""
    return _rotated(_hinv_base, fam, p, v, par, par2, v_is_first)


def check_family(fam, par, par2):
    if fam not in FAMILIES:
        raise ValueError(f"unsupported copula family {fam}; choose from {FAMILIES}")
    base = fam % 10
    par = -par if fam // 10 in (2, 3) else par
    ok = {
        0: True,
        1: abs(par) < 1,
        2: abs(par) < 1 and par2 > 2,
        3: par > 0,
        4: par >= 1,
        5: par != 0,
        6: par >= 1,
    }[base]
    if not ok:
        raise ValueError(f"invalid parameter(s) for copula family {fam}: {par}, {par2}")


def dimension(n_pairs):
    d = int(round((1 + (1 + 8 * n_pairs) ** 0.5) / 2))
    if d * (d - 1) // 2 != n_pairs:
        raise ValueError("length of 'family' must be d*(d-1)/2 for some dimension d")
    return d


def _tree_offsets(d):
    # pairs are listed tree by tree: d-1 in tree 1, d-2 in tree 2, ...
    return [sum(d - 1 - s for s in range(k)) for k in range(d - 1)]


def sample_vine(w, family, par, par2, type):
    """Map independent uniforms ``w`` of shape ``(d, ...)`` to vine uniforms.

    Pairs are ordered tree by tree, as in ``C2RVine`` and ``D2RVine``:
    C-vine 12, 13, ..., 1d, 23|1, ...; D-vine 12, 23, ..., 13|2, 24|3, ...
    """
    d, off = w.shape[0], _tree_offsets(w.shape[0])
    w = _clip(w)

    def pair(k):
        return family[k], par[k], par2[k]

    if type == "CVine":
        # cond[k] = F(x_k | x_0..x_{k-1}), which is simply w[k]
        out = [w[0]]
        for i in range(1, d):
            q = w[i]
            for k in range(i - 1, -1, -1):
                fam, p1, p2 = pair(off[k] + i - k - 1)
                q = hinv(fam, q, w[k], p1, p2, v_is_first=True)
            out.append(q)
        return jnp.stack(out)

    out, back = [w[0]], [w[0]]  # back[j] = F(x_j | x_{j+1}..x_{i-1})
    for i in range(1, d):
        q, fwd = w[i], []
        for j in range(i):
            fam, p1, p2 = pair(off[i - j - 1] + j)
            q = hinv(fam, q, back[j], p1, p2, v_is_first=True)
            fwd.append((fam, p1, p2, q))  # q = F(x_i | x_{j+1}..x_{i-1})
        back = [
            hfunc(fam, b, f, p1, p2) for b, (fam, p1, p2, f) in zip(back, fwd)
        ] + [q]
        out.append(q)
    return jnp.stack(out)
