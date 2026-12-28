"""esgjax: economic scenario generation from composable building blocks, in JAX."""

from ._core import TimeSeries
from .curves import YieldCurve, esgfwdrates, ycextra, ycinter
from .diagnostics import (
    CorrelationTest, MartingaleTest, MCConvergence, esgcortest, esgmartingaletest, esgmccv)
from .diffusions import simdiff
from .models import rg2plus, rpriceg2plus, rsvjd, rsvjdg2plus
from .plots import esgplotbands, esgplotshocks, esgplotts
from .pricing import calculatereturns, esgdiscountfactor, esgmcprices
from .shocks import simshocks
from .synthetic import generate_diverse_sv_paths, generate_svjd, generate_synthetic_returns

__version__ = "0.1.0"

__all__ = [
    "TimeSeries", "simshocks", "simdiff",
    "esgdiscountfactor", "esgmcprices", "calculatereturns",
    "esgmccv", "esgmartingaletest", "esgcortest",
    "MCConvergence", "MartingaleTest", "CorrelationTest",
    "ycinter", "ycextra", "esgfwdrates", "YieldCurve",
    "rsvjd", "rg2plus", "rpriceg2plus", "rsvjdg2plus",
    "generate_svjd", "generate_synthetic_returns", "generate_diverse_sv_paths",
    "esgplotbands", "esgplotts", "esgplotshocks",
]
