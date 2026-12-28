# Differences from the R package

Based on esgtoolkit 1.10.2 (commit 08b2e8f). The R findings come from reading
its source; R was not run. The figures come from re-implementing the R formula
in question in Python and comparing it with this package.

## Results that differ on purpose

| Where | R code | Here |
|---|---|---|
| `rsvjd` | Passes the simulated *variance* to GBM as its *volatility*. With the default parameters over one year, log-price volatility is 4.9% instead of 19%. | Square root taken. |
| `rpriceg2plus` | The convexity terms have the opposite sign to Brigo-Mercurio (4.14). A discounted 10-year bond drifts from 0.7830 to 0.7881 after 5 years. | Discounted bonds keep their price (0.7830). |
| `rpriceg2plus` | Forces prices to decrease with maturity, which distorts scenarios with negative rates. | Not applied. |
| `simshocks`, `"mm"` and `"hybridantimm"` | Standardise each *path* over time. All shocks of a path then sum to zero, so a GBM ends at the same value in every scenario. | Standardised across scenarios, at each date. |
| `esgdiscountfactor`, rates given as a path | When rates and prices share a grid, the factor at the first date is `exp(-r0*dt)`, not 1. | Factor is 1 at the first date; the rate at a date applies to the following period. |
| `esgmartingaletest`, `"ratio"` | Tests the mean of `-log(D X / p0)`, which is positive for a true martingale (Jensen), and pools dependent dates. It rejected 57% of true martingales at the 5% level (GBM, 10% volatility, 3 years, 100 scenarios). | Tests the mean of `D X / p0 - 1` across scenarios. |
| `calculatereturns`, `"basic"` | `lag(x)` shifts forward in R, giving `(x[t] - x[t-1]) / x[t+1]`. | `x[t] / x[t-1] - 1`. |
| `simdiff`, CIR | Reuses the default seed of `simshocks`, so the chi-square draws are not independent of the shocks. The branch for `4*theta1 <= theta3^2` and the Kou jumps read `[1]` from length-one C++ vectors, out of bounds. | Separate random streams; both branches tested. |
| `simdiff`, Kou jumps | The C++ passes `1/eta` as the *scale* of the jump size, while the 2020 paper defines `eta_up` and `eta_down` as mean jump sizes. | The paper's definition: `eta` is the mean log-jump. |
| `rg2plus` | Reads the zero rates as simple rates, `rpriceg2plus` as continuous ones. | Continuous in both. |
| Splines | Interpolate from the first maturity, with a straight line before it. The last `"HCSPL"` slope is 0. | Start from `P(0,0) = 1`; one-sided slope at the end. |
| `ycinter`, `"HCSPL"` | Needs integer maturities. | Any maturities, always on discount factors. |
| Nelson-Siegel, Svensson | Multi-start optimiser with bounds on every coefficient. | Search over the decay parameters only (same bounds), least squares for the rest. |
| Smith-Wilson extrapolation | Compares a simple forward over one output step with the UFR. | Compares the instantaneous forward. |
| `"TAG"` | Cell means estimated from 10,000 draws. | Exact cell means. |

Random numbers differ from R in every case, so paths cannot be matched one by one.

## Interface

- `lambda` is `lambda_`; `start_`/`end_` are `start`/`end` and take a time such
  as `2000` or `2000.25`, not a cycle; `seed` is `key`.
- `ycinter`/`ycextra` return rates, prices and forwards together, so there is no
  `typeres` and no `forwardrates`.
- `esgmartingaletest` returns an object to print or plot instead of printing.
- Invalid or incomplete arguments raise errors where R sometimes returned `NULL`.
- In `generate_svjd`, `horizon` is in years.

## Not included

- `simulate_rvine`, and `type = "RVine"` in `simshocks`: these rely on
  VineCopula's structure selection and fitting. Copula families supported in C-
  and D-vines are 0-6, 13, 14, 16, 23, 24, 26, 33, 34 and 36.
- `return_zoo`, the `"periodic"` spline, and the ADF and Ljung-Box checks in
  `martingale_test`.
