# esgjax

Economic scenario generation from composable building blocks, in JAX.

`esgjax` reimplements the design of the R package
[esgtoolkit](https://github.com/Techtonique/ESGtoolkit) by Thierry Moudiki: you
simulate shocks, feed them to diffusions, feed diffusions to other diffusions,
then discount and test the result. It is written natively in JAX, so R is not
needed, and any model you assemble can be compiled, vectorised, run on an
accelerator and differentiated. It is an independent package.

```bash
pip install .            # from this folder
pip install ".[plot]"    # with matplotlib
```

## Building blocks

```python
import jax, jax.numpy as jnp
import esgjax as eg

n, T, freq = 10_000, 1, "weekly"
k1, k2, k3 = jax.random.split(jax.random.key(0), 3)

# correlated shocks -> variance -> price: a Heston model
eps_v, eps_s = eg.simshocks(n, T, freq, method="antithetic", family=1, par=-0.7, key=k1)
v = eg.simdiff(n, T, freq, model="CIR", x0=0.04, theta1=0.2, theta2=5.0, theta3=0.5,
               eps=eps_v, key=k2)
S = eg.simdiff(n, T, freq, model="GBM", x0=100.0, theta1=0.03, theta2=v.map(jnp.sqrt),
               eps=eps_s, key=k3)

print(eg.esgmartingaletest(0.03, S, p0=100.0))
eg.esgplotbands(S)
```

What JAX adds, on the same blocks:

```python
def call(S0, vol):
    X = eg.simdiff(n, T, freq, x0=S0, theta1=0.03, theta2=vol)
    return eg.esgmcprices(0.03, X.map(lambda x: jnp.maximum(x - 105, 0)), maturity=T)

price, (delta, vega) = jax.jit(jax.value_and_grad(call, (0, 1)))(100.0, 0.2)
surface = jax.vmap(lambda s: call(100.0, s))(jnp.linspace(0.1, 0.4, 50))
```

| Stage | Functions |
|---|---|
| Shocks | `simshocks`: classic, antithetic, moment matching, both, TAG; C- and D-vine copulas |
| Diffusions | `simdiff`: GBM (Merton or Kou jumps), OU, CIR, with exact transitions |
| Pricing | `esgdiscountfactor`, `esgmcprices`, `calculatereturns` |
| Curves | `ycinter`, `ycextra`, `esgfwdrates` |
| Diagnostics | `esgmartingaletest`, `esgmccv`, `esgcortest` |
| Assembled models | `rsvjd`, `rg2plus`, `rpriceg2plus`, `rsvjdg2plus` |
| Synthetic data | `generate_svjd`, `generate_synthetic_returns`, `generate_diverse_sv_paths` |
| Plots | `esgplotbands`, `esgplotts`, `esgplotshocks` |

## Things to know

- **Output.** Simulations are `TimeSeries` objects of shape `(dates, scenarios)`
  with `start` and `deltat`, like R's `ts`. They are pytrees, support arithmetic,
  `.window()`, `.time` and `.map(fn)`, and convert with `np.asarray`.
- **Randomness.** `key` takes an int or a JAX key and defaults to 123. Two
  `simshocks` calls with the same key give the same shocks, so split keys when
  you need independent ones.
- **Under `jit`,** `n`, `horizon`, `frequency` and the string options must be
  ordinary Python values; everything else can be traced. Diagnostics and plots
  run outside `jit`.
- **Precision.** JAX defaults to 32-bit floats. For curve fitting and long daily
  horizons, call `jax.config.update("jax_enable_x64", True)` first.
- **Gradients** are pathwise. They are not valid for discontinuous payoffs, for
  the jump intensity `lambda_`, or for CIR when `4*theta1 <= theta3**2`, because
  Poisson counts carry no derivative.

[docs/esgjax_paper.ipynb](docs/esgjax_paper.ipynb) (also as a PDF) is a Python
edition of the original ESGtoolkit paper, with every example rerun.

[NOTES.md](NOTES.md) lists every place where results differ from the R package.
Run the tests with `pip install ".[test]" && pytest`.

BSD 3-Clause Clear, like the original.
