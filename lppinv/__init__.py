"""pylppinv: see README.md.

The same estimator is available in R (rlppinv), Julia (LPPinv.jl), MATLAB
(mlppinv, mlppinvl2) and Stata (lppinv, lppinvl2).
"""

__version__ = "5.1.2"

from .lppinv import lppinv

__all__ = [
    "lppinv",
    "__version__"
]
