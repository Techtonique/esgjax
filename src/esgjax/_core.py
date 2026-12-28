"""Shared plumbing: the time-series container, frequencies, keys, arguments."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

FREQUENCIES = {
    "annual": 1,
    "semi-annual": 2,
    "quarterly": 4,
    "monthly": 12,
    "weekly": 52,
    "daily": 252,
}


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["values"],
    meta_fields=["start", "deltat"],
)
@dataclass(frozen=True)
class TimeSeries:
    """Regularly spaced simulations, the counterpart of R's ``ts`` matrix.

    ``values`` has shape ``(dates, scenarios)``. ``start`` is the time of the
    first row and ``deltat`` the spacing. The class is a JAX pytree whose only
    leaf is ``values``, so it passes through ``jit``, ``vmap`` and ``grad``.
    """

    values: jax.Array
    start: float = 0.0
    deltat: float = 1.0

    __array_priority__ = 1000

    @property
    def shape(self):
        return self.values.shape

    @property
    def ndim(self):
        return self.values.ndim

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def frequency(self):
        return 1.0 / self.deltat

    @property
    def end(self):
        return self.start + (self.shape[0] - 1) * self.deltat

    @property
    def time(self):
        """Observation times, as a NumPy array."""
        return self.start + self.deltat * np.arange(self.shape[0])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        """Index the underlying array (returns a plain array)."""
        return self.values[idx]

    def __jax_array__(self):
        return self.values

    def __array__(self, dtype=None, copy=None):
        return np.array(self.values, dtype=dtype)

    def map(self, fn):
        """Apply a shape-preserving function, keeping the time axis."""
        return TimeSeries(fn(self.values), self.start, self.deltat)

    def index(self, t):
        """Row index of time ``t``."""
        i = int(round((t - self.start) / self.deltat))
        if not 0 <= i < len(self) or abs(self.start + i * self.deltat - t) > 1e-6:
            raise ValueError(
                f"time {t} is not on the grid [{self.start}, {self.end}] "
                f"with step {self.deltat}"
            )
        return i

    def window(self, start=None, end=None):
        """Rows whose time lies in ``[start, end]``, like R's ``window``."""
        tol = 1e-6 * self.deltat
        lo = 0 if start is None else int(
            np.ceil((start - self.start) / self.deltat - tol))
        hi = len(self) - 1 if end is None else int(
            np.floor((end - self.start) / self.deltat + tol))
        lo, hi = max(lo, 0), min(hi, len(self) - 1)
        if hi < lo:
            raise ValueError("empty window")
        return TimeSeries(
            self.values[lo:hi + 1], self.start + lo * self.deltat, self.deltat
        )

    def _binary(self, other, op):
        if isinstance(other, TimeSeries):
            if (
                abs(other.start - self.start) > 1e-9
                or abs(other.deltat - self.deltat) > 1e-9
                or len(other) != len(self)
            ):
                raise ValueError("time series have different time axes")
            other = other.values
        return TimeSeries(op(self.values, other), self.start, self.deltat)

    def __add__(self, o):
        return self._binary(o, operator.add)

    __radd__ = __add__

    def __mul__(self, o):
        return self._binary(o, operator.mul)

    __rmul__ = __mul__

    def __sub__(self, o):
        return self._binary(o, operator.sub)

    def __rsub__(self, o):
        return self._binary(o, lambda a, b: b - a)

    def __truediv__(self, o):
        return self._binary(o, operator.truediv)

    def __rtruediv__(self, o):
        return self._binary(o, lambda a, b: b / a)

    def __pow__(self, o):
        return self._binary(o, operator.pow)

    def __neg__(self):
        return self.map(operator.neg)


def values_of(x):
    return x.values if isinstance(x, TimeSeries) else jnp.asarray(x)


def match_arg(value, choices, name):
    """Exact match, else a unique prefix ("quart", "anti"), as in R."""
    if value in choices:
        return value
    hits = [c for c in choices if isinstance(value, str) and value and c.startswith(value)]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"{name!r} must be one of {list(choices)}, got {value!r}")


def periods_per_unit(frequency):
    if isinstance(frequency, str):
        return FREQUENCIES[match_arg(frequency.lower(), list(FREQUENCIES), "frequency")]
    if not frequency > 0:
        raise ValueError("a numeric 'frequency' must be positive")
    return frequency


def grid(n, horizon, frequency):
    """Return ``(steps, deltat)`` after checking ``n`` and ``horizon``."""
    if int(n) != n or n < 1:
        raise ValueError("'n' must be a positive integer")
    per_unit = periods_per_unit(frequency)
    m = round(horizon * per_unit)
    if m < 1 or abs(m - horizon * per_unit) > 1e-6:
        raise ValueError("'horizon' must be a positive whole number of periods")
    return m, 1.0 / per_unit


def as_key(key, tag=0):
    """Accept an int seed or a JAX key; ``tag`` separates the streams used by
    different functions, so equal keys never give dependent draws."""
    if isinstance(key, (int, np.integer)):
        key = jax.random.key(int(key))
    return jax.random.fold_in(key, tag)


def is_concrete(*xs):
    """True when no argument is being traced by jit/vmap/grad."""
    return not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(xs))
