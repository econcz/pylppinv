import datetime
import numbers
import numpy as np
from typing import Sequence
from collections.abc import Sequence as sq
from clsp import CLSP

class LPPinvInputError(Exception):
    """
    Exception raised for malformed or incompatible input of lppinv().

    The message and an optional error code are stored as attributes;
    str() appends the code, and as_dict() returns both for structured
    logging.

    Parameters
    ----------
    message : str, optional
        Description of the error. Defaults to a generic LPPinv message.

    code : int or str, optional
        Optional error code or identifier for downstream handling.

    Usage
    -----
    raise LPPinvInputError("A_ub and b_ub are incompatible", code=201)
    """

    def __init__(
        self,
        message: str = "An error occurred in LPPinv",
        code: int | str | None = None,
    ):
        self.message = message
        self.code    = code
        full_message = (f"{message} (Code: {code})" if code is not None
                        else message)
        super().__init__(full_message)

    def __str__(self) -> str:
        return (self.message if self.code is None
                else f"{self.message} [Code: {self.code}]")

    def as_dict(self) -> dict:
        """
        Return the error as a dictionary for structured logging or JSON output.
        """
        return {"error": self.message, "code": self.code}

def _float(x):
    """
    Return True if `x` can be stored as a float64 value (NaN and inf
    included); False for integers too large for a float (e.g. 10**400).
    """
    try:
        float(x)
        return True
    except (TypeError, ValueError, OverflowError):
        return False

def _numeric(x, name):
    """
    Return `x` (array_like) as a float64 array of at most 2 dimensions.

    An LPPinvInputError is raised for non-numeric, ragged, complex or
    higher-dimensional input, for masked entries and dates or times (also
    inside lists, tuples and object arrays), for a list or object array
    that contains itself and for a failing conversion method of `x`.
    """
    try:
        _leaves(x, name)                               # at any depth
        # a date or time would give days or seconds since 1970
        if np.asarray(x).dtype.kind in "mM":
            raise LPPinvInputError(f"{name} must be numeric, not a date or "
                                   f"time (convert it to numbers "
                                   f"explicitly).")
        # a complex number would drop the imaginary part
        if np.iscomplexobj(x):
            raise LPPinvInputError(f"{name} must be real, not complex.")
        a = np.asarray(x, dtype=np.float64)
    except LPPinvInputError:
        raise
    except (TypeError, ValueError, OverflowError):
        raise LPPinvInputError(f"{name} must be a numeric array (not "
                               f"ragged).")
    except Exception as e:
        # e.g. a RuntimeError of its __array__
        raise LPPinvInputError(f"{name} could not be converted to a "
                               f"numeric array ({type(e).__name__}: "
                               f"{e}).") from e
    if a.ndim > 2:
        raise LPPinvInputError(f"{name} must have at most 2 dimensions, "
                               f"got {a.ndim}.")
    return a

def _leaves(x, name):
    """
    Check the entries of `x` at any depth (lists, tuples, object arrays).

    np.asarray() converts such entries one by one, so that a masked 99
    would become 99 and a datetime64 its days since 1970. An
    LPPinvInputError is therefore raised for a masked entry (np.ma), a date
    or time (datetime64, timedelta64, datetime.date, .time, .timedelta) and
    a list or object array that contains itself. Arrays of a numeric dtype
    are not walked; a container repeated without a cycle is walked once.
    """
    when  = (np.datetime64, np.timedelta64, datetime.date, datetime.time,
             datetime.timedelta)
    stack = [(x, False)]
    # ids of the open (on the current path) and of the walked containers
    path  = set()
    seen  = set()
    while stack:
        v, leave = stack.pop()
        # all entries of v are walked: v leaves the path
        if leave:
            path.discard(id(v))
            continue
        if v is np.ma.masked or (isinstance(v, np.ndarray) and
                                 np.ma.is_masked(v)):
            raise LPPinvInputError(f"{name} must not contain masked "
                                   f"(missing) values.")
        if isinstance(v, when) or (isinstance(v, np.ndarray) and
                                   v.dtype.kind in "mM"):
            raise LPPinvInputError(f"{name} must be numeric, not a date or "
                                   f"time (convert it to numbers "
                                   f"explicitly).")
        if isinstance(v, np.ndarray) and v.dtype == object:
            items = v.ravel().tolist()                 # entries, not rows
        elif isinstance(v, (list, tuple)):
            items = v
        else:
            continue
        if id(v) in path:                              # inside itself
            raise LPPinvInputError(f"{name} must not contain itself (a "
                                   f"cyclic list or array).")
        if id(v) not in seen:                          # [a, a]: walk a once
            path.add(id(v))
            seen.add(id(v))
            stack.append((v, True))
            stack.extend((e, False) for e in items)

def lppinv(
    c: Sequence[float] | None = None,
    A_ub: Sequence[Sequence[float]] | None = None,
    b_ub: Sequence[float] | None = None,
    A_eq: Sequence[Sequence[float]] | None = None,
    b_eq: Sequence[float] | None = None,
    non_negative: bool = True,
    bounds: (list[tuple[float | None, float | None]]
             | tuple[float | None, float | None] | None) = None,
    replace_value: float | None = np.nan,
    tolerance: float = np.sqrt(np.finfo(float).eps),
    cond_tolerance: float | None = None,
    slack_sign: bool = True,
    *args,
    **kwargs,
) -> CLSP:
    """
    Solve a linear program via the Convex Least Squares Programming (CLSP)
    estimator.

    The constraints are written in the canonical form of CLSP,
    [A_ub | I; A_eq | 0] @ [x; s] = [b_ub; b_eq], where s are the slacks
    of the inequality rows. The bounds on x and the signs of s (s ≥ 0) are
    enforced exactly in both steps of CLSP; the rows themselves are
    least-squares rows, met up to solver accuracy if the constraints are
    feasible within the numerical rank (rcond) of the canonical matrix.
    The objective c is not optimized: for alpha = 1 and Z = I, the result
    is the minimum-norm point (x, s) among the bounded least-squares
    solutions, a feasible but in general not an optimal point of the LP.

    Parameters (SciPy linprog-compatible)
    -------------------------------------
    c : array_like of shape (p,), optional
        Objective function coefficients. Accepted for API parity; not used
        by CLSP.
    A_ub : array_like of shape (i, p), optional
        Matrix of the inequality rows A_ub @ x <= b_ub.
    b_ub : array_like of shape (i,), optional
        Right-hand side vector of the inequality rows. Rows with
        b_ub = +inf impose no restriction and are dropped; -inf (no
        feasible x) raises an LPPinvInputError.
    A_eq : array_like of shape (j, p), optional
        Matrix of the equality rows A_eq @ x = b_eq.
    b_eq : array_like of shape (j,), optional
        Right-hand side vector of the equality rows; ±inf raises an
        LPPinvInputError. In A_ub, b_ub, A_eq and b_eq, masked entries
        (np.ma) and dates or times (datetime64, timedelta64, datetime),
        also inside lists, tuples and object arrays, and a failing
        conversion method (e.g. __array__) raise an LPPinvInputError.
    non_negative : bool, default = True
        If True, a missing (None) lower bound is replaced by 0, and
        negative bounds raise an LPPinvInputError. If False, no default
        non-negativity is applied.
    bounds : sequence of (low, high), optional
        Bounds on the variables, passed to CLSP as `bounds` and enforced
        exactly. A single pair (low, high) (a tuple, list or 1-D array) is
        applied to all variables; a sequence of pairs or a (p, 2) array
        gives one pair per variable. None denotes an unbounded side (a
        lower bound of 0 if `non_negative` is True). If None, the bounds
        are (0, None) for each variable if `non_negative` is True and none
        otherwise. Empty sequences are rejected. Each pair must contain
        two real scalars or None; malformed pairs raise an
        LPPinvInputError.
    replace_value : float or None, default = np.nan
        Replacement value for every element of the returned x that
        violates its bounds by more than `tolerance` (a safeguard: the
        bounds are enforced exactly by CLSP). If None, no element is
        replaced (as in pytmpinv).
    tolerance : float, optional
        Tolerance of CLSP (bounded least squares, Step 2 verification) and
        of the bound check of `replace_value`. Default (also for None) is
        the square root of machine epsilon.
    cond_tolerance : float or None, default = None
        Singular-value cutoff for the custom condition number function.
        If None, the implementation uses an internal relative cutoff of
        1e-14.
    slack_sign : bool, default = True
        If True, the slacks of the inequality rows must be ≥ 0, so that
        A_ub @ x <= b_ub is free on its feasible side and a least-squares
        row on its infeasible side. If False, the slacks are free and the
        inequality rows impose no restriction.

    Parameters (CLSP, passed in **kwargs)
    -------------------------------------
    r : int, default = 1
        Number of refinement iterations (no effect without model rows M,
        which lppinv() does not build).
    Z : np.ndarray or None
        Symmetric idempotent matrix (projector) on [x; s] for the
        Bott–Duffin inverse; with bounds or signed slacks, it must be
        diagonal (0/1).
    rcond : float or bool, default = False
        Relative cutoff on the singular values of the canonical matrix
        (False: sqrt(max(A.shape)·eps); True: `tolerance`).
    iteration_limit : int, default = 50
        Maximum number of passes of the bounded least-squares step.
    final : bool, default = True
        If True, the second step of CLSP is solved.
    alpha : float or None, default = None
        Regularization parameter in [0, 1] (0: Lasso, 1: Ridge, otherwise
        Elastic Net), a single value; None means 1.
    scale : bool, default = False
        If True, the columns of the canonical matrix are equilibrated.
    solver, other keyword arguments
        CVXPY solver and options for the second step of CLSP.

    Returns
    -------
    CLSP
        The fitted CLSP object. Consult https://pypi.org/project/pyclsp/

    Raises
    ------
    LPPinvInputError
        If the constraint sets, the bounds, `non_negative`, `slack_sign`
        or `replace_value` are malformed, or if alpha is a sequence.
        Errors detected by CLSP (e.g. an invalid scalar alpha) raise a
        CLSPError.

    Examples
    --------
    >>> import numpy as np
    >>> from lppinv import lppinv
    >>> # x1 + x2 <= 4, x1 - x2 <= 1, x1 + 3 x2 <= 9, x >= 0
    >>> model = lppinv(A_ub=[[1, 1], [1, -1], [1, 3]], b_ub=[4, 1, 9])
    >>> print(np.round(model.x.ravel(), 4), np.round(model.y.ravel(), 4))
    [2. 2.] [0. 1. 1.]
    """
    # the scalar options, validated before any use
    for name, v in (("non_negative", non_negative),
                    ("slack_sign", slack_sign)):
        if not (isinstance(v, (bool, np.bool_)) or
                (isinstance(v, numbers.Integral) and v in (0, 1))):
            raise LPPinvInputError(f"{name} must be True or False.")
    if replace_value is not None and (isinstance(replace_value,
                                                 (bool, np.bool_)) or
                                      not isinstance(replace_value,
                                                     numbers.Real) or
                                      not _float(replace_value)):
        raise LPPinvInputError("replace_value must be None or a number.")
    # None gives the default, also for the bound check of x
    if tolerance is None:
        tolerance = np.sqrt(np.finfo(float).eps)

    # (A_ub, b_ub), (A_eq, b_eq) Check and convert the constraint sets
    if (not ((A_ub is not None and b_ub is not None) or
             (A_eq is not None and b_eq is not None))
            or ((A_ub is None) ^ (b_ub is None))
            or ((A_eq is None) ^ (b_eq is None))):
        raise LPPinvInputError("At least one complete constraint set "
                               "(A_ub, b_ub) or (A_eq, b_eq) must be "
                               "provided.")
    if A_ub is not None:
        A_ub = _numeric(A_ub, "A_ub")
        # a scalar or a vector is one row
        if A_ub.ndim < 2:
            A_ub = A_ub.reshape(1, -1)
        b_ub = _numeric(b_ub, "b_ub").reshape(-1, 1)
        if np.any(b_ub == -np.inf):                    # x ≤ -inf: infeasible
            raise LPPinvInputError("b_ub must not contain -inf (no x "
                                   "satisfies A_ub @ x <= -inf).")
        if A_ub.shape[0] != b_ub.shape[0]:
            raise LPPinvInputError(f"A_ub and b_ub must have the same number "
                                   f"of rows: "
                                   f"{A_ub.shape[0]} vs {b_ub.shape[0]}.")
        n_vars = A_ub.shape[1]                         # number of variables
    if A_eq is not None:
        A_eq = _numeric(A_eq, "A_eq")
        # a scalar or a vector is one row
        if A_eq.ndim < 2:
            A_eq = A_eq.reshape(1, -1)
        b_eq = _numeric(b_eq, "b_eq").reshape(-1, 1)
        if np.any(np.isinf(b_eq)):                     # A_eq @ x = ±inf
            raise LPPinvInputError("b_eq must not contain inf or -inf.")
        if A_eq.shape[0] != b_eq.shape[0]:
            raise LPPinvInputError(f"A_eq and b_eq must have the same number "
                                   f"of rows: "
                                   f"{A_eq.shape[0]} vs {b_eq.shape[0]}.")
        n_vars = A_eq.shape[1]                         # number of variables

    # (bounds), (b) Normalize the bounds, build the right-hand side
    if bounds is None:
        bounds = (0 if non_negative else None, None)
    if isinstance(bounds, np.ndarray):                 # e.g. (p, 2) array
        bounds = bounds.tolist()

    def pair(v):
        # an array that is not 1-D is not a pair
        if isinstance(v, np.ndarray) and v.ndim != 1:
            return False
        return (isinstance(v, (sq, np.ndarray)) and
                not isinstance(v, str) and len(v) == 2 and
                all(s is None or isinstance(s, numbers.Real) for s in v))

    if pair(bounds):
        bounds = [tuple(bounds)] * n_vars              # replicate (low, high)
    elif isinstance(bounds, sq) and not isinstance(bounds, str):
        bounds = list(bounds)
        if not all(pair(v) for v in bounds):
            raise LPPinvInputError("Each bounds element must be a (low, "
                                   "high) pair.")
        if not bounds or (len(bounds) != 1 and len(bounds) != n_vars):
            raise LPPinvInputError(f"Bounds length {len(bounds)} does not "
                                   f"match number of variables {n_vars}.")
        elif len(bounds) == 1:
            bounds = bounds * n_vars                   # replicate (low, high)
    else:
        raise LPPinvInputError("Each bounds element must be a (low, high) "
                               "pair.")
    # 10**400 has no float value (an OverflowError in CLSP)
    if not all(v is None or _float(v) for lh in bounds for v in lh):
        raise LPPinvInputError("bounds must be numbers within the float "
                               "range.")
    if non_negative and any((l is not None and l < 0) or
                            (h is not None and h < 0) for l, h in bounds):
        raise LPPinvInputError("Negative lower or upper bounds are not "
                               "allowed in linear programs.")
    # a missing lower bound is 0 if non_negative (x ≥ 0 by default)
    bounds = [(l if l is not None else (0 if non_negative else None), h)
              for l, h in bounds]
    b = np.empty((0, 1))
    if b_ub is not None:
        b = b_ub
    if b_eq is not None:
        b = np.vstack([b, b_eq])

    # (C), (S) Constraint rows [A_ub; A_eq] and slack block [I; 0] of A
    if A_ub is not None and A_eq is not None:
        if A_ub.shape[1] != A_eq.shape[1]:
            raise LPPinvInputError(f"A_ub and A_eq must have the same number "
                                   f"of columns: "
                                   f"{A_ub.shape[1]} vs {A_eq.shape[1]}.")
    C = np.empty((0, n_vars))
    S = np.empty((0, 0))
    if A_ub is not None:
        C = A_ub
        S = np.eye(A_ub.shape[0])
    if A_eq is not None:
        C = np.vstack([C, A_eq])
        S = np.vstack([S, np.zeros((A_eq.shape[0], S.shape[1]))])

    # (result) Estimate the general CLSP problem
    assert C.shape[0] == S.shape[0] == b.shape[0], (
        f"Row mismatch: C={C.shape}, S={S.shape}, b={b.shape}")
    if isinstance(kwargs.get("alpha"), (list, tuple, np.ndarray)):
        raise LPPinvInputError("alpha must be a single value in [0, 1]; "
                               "selection by NRMSE was removed in 5.0.0.")
    kw = {k: v for k, v in kwargs.items() if k not in {"problem", "C", "S",
                                                       "M", "b"}}
    finite_rows  = b[:, 0] != np.inf                   # b_ub = +inf: dropped
    nonzero_cols = ~np.all(S[finite_rows, :] == 0,
                           axis=0)                     # their slack columns
    if not np.any(finite_rows):
        raise LPPinvInputError("At least one constraint with a finite "
                               "right-hand side must be provided.")
    result = CLSP().solve(*args,
                          problem='general', C=(C[finite_rows, :]),
                          S=(S[finite_rows, :]
                             )[:, nonzero_cols],
                          b=(b[finite_rows, :]),
                          bounds=bounds,
                          slack_sign=slack_sign,
                          tolerance=tolerance,
                          cond_tolerance=cond_tolerance, **kw)

    # (result) Replace out-of-bound values with `replace_value`; None
    # replaces nothing (as in pytmpinv)
    if replace_value is not None:
        x    = result.x.reshape(-1, 1)
        x_lb = result.x_lb.reshape(-1, 1)
        x_ub = result.x_ub.reshape(-1, 1)
        x[(x < x_lb - tolerance) | (x > x_ub + tolerance)] = replace_value
        result.x = x.reshape(result.x.shape)

    return result
# an extra line to even the total number
