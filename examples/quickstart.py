"""Compose shocks and diffusions into a Bates model, check it, differentiate it."""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

import esgjax as eg

n, horizon, freq = 10_000, 1, "weekly"
S0, r, V0, kappa, theta, volvol, rho = 100.0, 0.03, 0.04, 5.0, 0.04, 0.5, -0.7
lam, mu_J, sigma_J = 0.5, -0.1, 0.1


def simulate(S0, V0, key):
    k1, k2, k3 = jax.random.split(key, 3)
    # 1. correlated shocks
    eps_v, eps_s = eg.simshocks(n, horizon, freq, method="antithetic",
                                family=1, par=rho, key=k1)
    # 2. variance
    v = eg.simdiff(n, horizon, freq, model="CIR", x0=V0, theta1=kappa * theta,
                   theta2=kappa, theta3=volvol, eps=eps_v, key=k2)
    # 3. price, driven by the simulated volatility
    return eg.simdiff(n, horizon, freq, model="GBM", x0=S0, theta1=r - lam * mu_J,
                      theta2=v.map(jnp.sqrt), lambda_=lam, mu_z=mu_J,
                      sigma_z=sigma_J, eps=eps_s, key=k3)


def call_price(S0, V0, key, strike=105.0):
    S = simulate(S0, V0, key)
    return eg.esgmcprices(r, S.map(lambda s: jnp.maximum(s - strike, 0.0)), maturity=horizon)


key = jax.random.key(0)
S = simulate(S0, V0, key)
test = eg.esgmartingaletest(r, S, S0)
print("smallest p-value of the martingale test:", test.p_value.min().round(3))

price, (delta, dV0) = jax.jit(jax.value_and_grad(call_price, (0, 1)))(S0, V0, key)
print(f"call {price:.3f}   delta {delta:.3f}   dC/dV0 {dV0:.2f}")

# price under 200 initial variances at once
grid = jnp.linspace(0.01, 0.09, 200)
print("price range over V0:", jax.vmap(lambda v: call_price(S0, v, key))(grid)[jnp.array([0, -1])])

fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
eg.esgplotbands(S, ax=axs[0]).set_title("Bates price scenarios")
eg.esgplotbands(test, ax=axs[1]).set_title("Martingale test")
fig.savefig("quickstart.png", dpi=130)
