# Linear Programming via Regularized Least Squares

**Linear Programming via Regularized Least Squares (LPPinv)** reformulates linear programs as structured least-squares problems and solves them with the two-step [Convex Least Squares Programming (CLSP)](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming") estimator:

1. a pseudoinverse projection followed by bounded-variable least squares, which fits the inequality and equality rows while enforcing the bounds on the variables and the signs of the inequality slacks exactly;
2. a convex-programming correction that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.

LPPinv is intended for **underdetermined**, **ill-posed** and **infeasible** linear problems. If the constraints are feasible (within the numerical rank of `A`), it returns a feasible point (for the default α = 1, the one of minimum norm); if they are not, the least-squares compromise between the constraint rows. The objective `c` is accepted for compatibility with `scipy.optimize.linprog` but is **not optimized**, so LPPinv is no substitute for an LP solver when the objective matters (see [LPPinv versus an LP Solver](#lppinv-versus-an-lp-solver)).

If you use LPPinv, please cite the method listed in the [Bibliography](#bibliography) (see [Citing](#citing)). Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/pylppinv/blob/main/CHANGELOG.md).

The same estimator is available in R ([rlppinv](https://cran.r-project.org/package=rlppinv) 3.1.0, which implements the methodology of pylppinv 5.1.0), Julia ([LPPinv.jl](https://github.com/econcz/LPPinv.jl) 1.0.0, a port of rlppinv), MATLAB ([mlppinv](https://github.com/econcz/mlppinv) 1.1.2, which needs the Optimization Toolbox only for α < 1, and [mlppinvl2](https://github.com/econcz/mlppinvl2) 1.1.2 for α = 1 without it) and Stata ([`lppinv`](https://github.com/econcz/stata-lppinv) 2.1.0, which calls pylppinv, and [`lppinvl2`](https://github.com/econcz/stata-lppinvl2) 2.1.0, a Mata port for α = 1). They follow the same methodology, and their READMEs and help files contain similar examples with their output (examples with random data differ by the random-number generator).

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [How LPPinv Works](#how-lppinv-works): [The Canonical Form](#the-canonical-form), [The Estimator](#the-estimator) ([Soft Rows and Hard Bounds](#soft-rows-and-hard-bounds), [Step 1](#step-1-bounded-least-squares), [Step 2](#step-2-convex-correction)), [LPPinv versus an LP Solver](#lppinv-versus-an-lp-solver)
- [Examples](#examples):
  [1. An Underdetermined Problem](#1-an-underdetermined-problem),
  [2. Infeasible Constraints](#2-infeasible-constraints-soft-rows),
  [3. Bounds and Slack Signs](#3-bounds-and-slack-signs),
  [4. Step 2 and α](#4-step-2-and-α),
  [5. Reading the Results](#5-reading-the-results)
- [User Reference](#user-reference)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [Citing](#citing) · [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```bash
pip install pylppinv
```

The package requires Python ≥ 3.11 (tested on Python 3.11, 3.12 and 3.13).

- **Dependencies.** numpy and [pyclsp](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming") ≥ 5.1.0 (installed automatically, together with scipy, cvxpy and its solvers); numpy ≥ 2.0 is the minimum of cvxpy 1.8.1.
- **NumPy on macOS.** The NumPy 2.0 and 2.1 wheels issue spurious *RuntimeWarning*s in ordinary matrix products (see the [pyclsp README](https://pypi.org/project/pyclsp/)); upgrade NumPy (2.4.6 and 2.5.5 do not issue them) if they appear.

## Quick Start

A small LP solved by `scipy.optimize.linprog` and by LPPinv. This and every example below are self-contained; the output shown was produced by running them with pylppinv 5.0.1 and pyclsp 5.0.1 (numpy 64-bit floats; the last digits of solver-dependent values may differ across platforms and solver versions).

```python
import numpy as np
from scipy.optimize import linprog
from lppinv import lppinv

# LP: maximize x1 + 2 x2 subject to x1 + x2 ≤ 4, x1 - x2 ≤ 1,
# x1 + 3 x2 ≤ 9, x ≥ 0
c = np.array([-1.0, -2.0])  # linprog minimizes c @ x
A_ub = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, 3.0]])
b_ub = np.array([4.0, 1.0, 9.0])
# the LP optimum (a vertex)
lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None))
model = lppinv(c=c, A_ub=A_ub, b_ub=b_ub)  # c is accepted, but not used

# results
print("linprog: x =", np.round(lp.x, 4), " c @ x =", round(c @ lp.x, 4))
print("lppinv:  x =", np.round(model.x.ravel(), 4),
      " c @ x =", round(float(c @ model.x.ravel()), 4))
print("slacks s = b_ub - A_ub @ x:", np.round(model.y.ravel(), 4))
print("rho =", f"{model.rho:.1e}", " status:", model.status["final"])
```

Output:

```text
linprog: x = [1.5 2.5]  c @ x = -6.5
lppinv:  x = [2. 2.]  c @ x = -6.0
slacks s = b_ub - A_ub @ x: [0. 1. 1.]
rho = 2.0e-15  status: optimal
```

`linprog` returns the optimum of the LP, the vertex (1.5, 2.5). LPPinv ignores `c` and returns the feasible point with the smallest ‖x‖² + ‖s‖², x = (2, 2): it lies on the first constraint (s₁ = 0) but is not a vertex, so it is a feasible, but not an optimal, solution of the LP.

- **ρ and status.** Look first at ρ (`model.rho`) and `model.status`: ρ ≈ 0 means that the constraints are met (within the numerical rank of `A`, see [Step 1](#step-1-bounded-least-squares)), and *'optimal'* means that Step 2 was solved and verified.
- **Slacks.** The slacks of the inequality rows are returned in `model.y`.

See [LPPinv versus an LP Solver](#lppinv-versus-an-lp-solver) for what each method returns.

## How LPPinv Works

### The Canonical Form

`lppinv()` accepts the constraints of `scipy.optimize.linprog`: `A_ub` @ x ≤ `b_ub`, `A_eq` @ x = `b_eq` and `bounds` on x. Each inequality row receives a slack variable s ≥ 0, and the constraints are written as one linear system in the canonical form of CLSP:

```text
A z = b,      A = [ A_ub  I ]      z = [ x ]      b = [ b_ub ]
                  [ A_eq  0 ]          [ s ]          [ b_eq ]

lb ≤ x ≤ ub   (bounds, x ≥ 0 by default),      s ≥ 0   (slack_sign=True)
```

In the notation of pyclsp, LPPinv solves a general problem (`problem="general"`, i.e. neither AP nor CMLS) with `C` = [`A_ub`; `A_eq`], `S` = [I; 0] (S_ii = +1 encodes "≤"), no model rows (`M`), `bounds` on x and `slack_sign=True`. x is returned as `model.x` and s as `model.y`.

Rows with `b_ub` = +inf impose no restriction and are dropped together with their slacks; `b_ub` = −inf (no x satisfies the row) and an infinite `b_eq` raise an *LPPinvInputError*.

### The Estimator

CLSP solves the canonical system in two steps:

1. **Step 1** finds the best least-squares fit of the rows: the minimum-norm pseudoinverse solution or, with bounds on x or signed slacks (the default), a bounded least-squares solution (bounded-variable least squares, BVLS).
2. **Step 2** (`final=True`, the default) keeps this fit and selects, among all points (x, s) that attain it, the one closest to the unbounded pseudoinverse estimate (`model.zhat0`) in a Lasso, Ridge or Elastic Net sense (α), subject to the bounds.

The properties that matter most in practice:

- **Soft rows, exact bounds.** The inequality and equality rows are least-squares rows; only the bounds on x and the signs of the slacks are exact ([Soft Rows and Hard Bounds](#soft-rows-and-hard-bounds)).
- **ρ and `residual`.** ρ (`model.rho`) is the smallest residual of the *retained* system under the bounds, i.e. after the singular-value cutoff `rcond`; ρ = 0 means feasibility within this numerical rank, not that the rows hold exactly. `model.residual` is the residual of the returned z on the original rows; it equals ρ up to solver accuracy unless singular values were discarded.
- **α.** All values of α attain the same ρ and only select among the equally well-fitting points; the default α = 1 (Ridge) gives the minimum-norm point (for `Z` = I) ([Step 2](#step-2-convex-correction)).
- **Working set.** `model.fixed` reports the final working set of Step 1, not the set of components at a bound ([Step 1](#step-1-bounded-least-squares)).

All calculations are performed in numpy.float64 precision; the details of the algorithm are in the [pyclsp README](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming").

#### Soft Rows and Hard Bounds

The rows of `A` are fitted *in least squares*, as in pyclsp:

- **Feasible constraints** (within the numerical rank of `A`) are met up to the numerical tolerance.
- **Infeasible constraints** are traded off against each other as soft least-squares rows. An individual row can still be met exactly: for x₁ = 0, x₁ = 2 and x₂ = 3, the fit is (1, 3), which meets the third row; with equal weights in Example 2, neither row is met.
- **Inequality rows** are free on their feasible side (the slack s ≥ 0 absorbs the difference) and least-squares rows on their infeasible side (s = 0); **equality rows** are least-squares rows.
- **Exact restrictions.** Only the bounds on x and the signs of the slacks are exact (hard) restrictions, enforced in both steps.

#### Step 1: Bounded Least Squares

Step 1 of CLSP computes the unbounded estimate zhat0 = `A`_k⁺`b` (`model.zhat0`) from one SVD of `A` (`A`_k is `A` with the singular values below the cutoff `rcond` set to zero) and solves the bounded least-squares problem

```text
zhat ∈ argmin ‖b − A_k z‖₂   subject to   lb ≤ x ≤ ub,   s ≥ 0
```

by bounded-variable least squares (Lawson–Hanson, Stark–Parker), verified by the full KKT conditions, with `scipy.optimize.lsq_linear(..., method="bvls")` as a fallback (`model.zhat`, `model.status["step1"]`).

The smallest residual norm ρ = ‖`b` − `A`_k·zhat‖₂ (`model.rho`) measures the infeasibility of the constraint system *retained by the cutoff* `rcond`: ρ = 0 if the constraints are feasible within the numerical rank of `A`, and ρ > 0 otherwise.

- **Truncation.** Feasibility of the original equations can be lost to this truncation, i.e. a feasible but ill-conditioned system can be returned with ρ > 0 (see *Numerical rank* in [Limitations](#limitations)).
- **`residual`.** `model.residual` = ‖`b` − `A`·z‖₂ is the residual norm of the returned z on the original rows; it equals ρ (up to solver accuracy) unless singular values were discarded.

**Working set.** The components of z (x followed by s) in the final working set of Step 1, i.e. fixed at a bound by the active-set method, are reported in `model.fixed`. This is not the same as lying at a bound, since a free component can also end at a bound: with `A_eq` = I₂, `b_eq` = (2, 1) and bounds (0, 2), the fit is x = (2, 1) and both flags of `model.fixed` are *False*, although x1 is at its upper bound.

#### Step 2: Convex Correction

If `final=True` (the default), Step 2 of CLSP keeps the fitted vector w* = `A`_k·zhat fixed and selects

```text
z* = argmin (1 − α)‖z − zhat0‖₁ + α‖z − zhat0‖₂²
     subject to   A_k z = w*,   lb ≤ x ≤ ub,   s ≥ 0
```

- **α selects, ρ stays.** All α attain the same residual ρ; α only selects among the equally well-fitting solutions.
- **α = 1** (Ridge, the default): z* is the minimum-norm point (x, s) for `Z` = I, i.e. the point with the smallest ‖x‖² + ‖s‖² among all bounded least-squares solutions; for feasible constraints, the feasible point of minimum norm.
- **α = 0** (Lasso) **and 0 < α < 1** (Elastic Net): z* minimizes the L1 or mixed distance to zhat0 (Example 4).
- **Verification.** The solution is verified (`model.status["final"]`); if the solver fails, z = zhat is returned with a *RuntimeWarning*.

### LPPinv versus an LP Solver

An LP solver and LPPinv return different points:

- **An LP solver** optimizes the objective `c` over the feasible set: an underdetermined LP can have a unique optimum, or none if the objective is unbounded on the feasible set, and the solver returns no solution if the constraints are infeasible.
- **LPPinv** does not optimize `c` (it is accepted for API parity only): it fits the constraint rows by least squares and uses its norm criterion to select a solution, i.e. the minimum-norm point for α = 1 or the point closest to the anchor zhat0 in the L1/L2 sense for α < 1. The result is:
  - for constraints feasible within the numerical rank of `A`, a feasible point, generally not an optimal one ([Quick Start](#quick-start));
  - for infeasible constraints, the least-squares compromise between the rows ([Soft Rows and Hard Bounds](#soft-rows-and-hard-bounds)).

LPPinv is therefore no substitute for an LP solver when the objective matters; it is useful when a regularized point of an underdetermined, ill-posed or infeasible linear system is sought.

## Examples

### 1. An Underdetermined Problem

A random problem with 500 non-negative variables, 50 inequality rows and 25 equality rows: the constraints are feasible, and LPPinv returns the feasible point of minimum norm.

```python
import numpy as np
from lppinv import lppinv

# LPRLS/QPRLS, based on an underdetermined problem with x ≥ 0
seed = 123456789
rng = np.random.default_rng(seed)

# sample (dataset)
A_ub = rng.normal(size=(50, 500))  # underdetermined LP/QP matrix
A_eq = rng.normal(size=(25, 500))  # underdetermined LP/QP matrix
b_ub = rng.normal(size=(50, 1))  # may be inconsistent with A_ub
b_eq = rng.normal(size=(25, 1))  # may be inconsistent with A_eq
model = lppinv(
    A_ub=A_ub, A_eq=A_eq, b_ub=b_ub, b_eq=b_eq,
    non_negative=True,  # x ≥ 0 (default)
    r=1,  # a solution without refinement
    alpha=1.0  # unique, minimum-norm (α = 1)
)

# results
x = model.x.ravel()
s = model.y.ravel()  # slacks of the A_ub rows
print("status:", model.status["step1"], "/", model.status["final"])
print("x hat: min =", round(x.min(), 4), " max =", round(x.max(), 4),
      " zeros =", int(np.sum(x == 0)), "of", x.size)
print("slacks: min =", round(s.min(), 4))
print("rho =", f"{model.rho:.1e}", " residual =", f"{model.residual:.1e}")
print("max(A_ub @ x - b_ub) =", f"{np.max(A_ub @ x - b_ub.ravel()):.1e}")
print("max|A_eq @ x - b_eq| =",
      f"{np.max(np.abs(A_eq @ x - b_eq.ravel())):.1e}")
```

Output:

```text
status: converged / optimal
x hat: min = 0.0  max = 0.1252  zeros = 263 of 500
slacks: min = 0.0
rho = 1.4e-14  residual = 1.4e-14
max(A_ub @ x - b_ub) = 3.3e-15
max|A_eq @ x - b_eq| = 3.9e-15
```

The constraints are feasible (ρ ≈ 0 and, on the original rows, `residual` ≈ 0): the estimate satisfies `A_ub` @ x ≤ `b_ub` and `A_eq` @ x = `b_eq` up to rounding, with x ≥ 0 and s ≥ 0 enforced exactly; 263 of the 500 components of x are at their lower bound 0. Among the feasible points, Step 2 (α = 1) returns the one with the smallest ‖x‖² + ‖s‖².

### 2. Infeasible Constraints: Soft Rows

Two contradictory rows show how infeasible constraints are traded off ([Soft Rows and Hard Bounds](#soft-rows-and-hard-bounds)) and how a row weight changes the compromise.

```python
import numpy as np
from lppinv import lppinv

# Infeasible constraints: x1 + x2 ≤ 1 and x1 + x2 = 3, x ≥ 0
A_ub = np.array([[1.0, 1.0]])
b_ub = np.array([1.0])
A_eq = np.array([[1.0, 1.0]])
b_eq = np.array([3.0])
for weight in (1.0, 1.0e3):  # weight of the equality row
    model = lppinv(A_ub=A_ub, b_ub=b_ub, A_eq=weight * A_eq, b_eq=weight * b_eq)
    x = model.x.ravel()
    print(f"weight = {weight:g}: x = {np.round(x, 4)}, "
          f"x1 + x2 = {x.sum():.4f}, s = {model.y[0, 0]:.4f}")
    print(f"  rho = {model.rho:.4f}, residual = {model.residual:.4f}, "
          f"step1 = {model.status['step1']}, final = {model.status['final']}, "
          f"kappaA = {model.kappaA:.1f}")
```

Output:

```text
weight = 1: x = [1. 1.], x1 + x2 = 2.0000, s = 0.0000
  rho = 1.4142, residual = 1.4142, step1 = converged, final = optimal, kappaA = 3.2
weight = 1000: x = [1.5 1.5], x1 + x2 = 3.0000, s = 0.0000
  rho = 2.0000, residual = 2.0000, step1 = converged, final = optimal, kappaA = 1414.2
```

No x satisfies both rows.

- **Equal weights.** Both rows are least-squares rows on their violated sides (s = 0), and the estimate is the compromise x1 + x2 = 2 with ρ = √2.
- **A large weight.** Neither row is a hard constraint: scaling a row (and its right-hand side) by a large weight makes it nearly binding (here, the equality), at the cost of a larger κ(`A`); this is a penalty approach, and ρ then refers to the weighted system.

### 3. Bounds and Slack Signs

The same infeasible rows under different bounds and slack signs: bounds are always met exactly, and free slacks remove the inequality restriction.

```python
import numpy as np
from lppinv import lppinv

# Bounds and slack signs: x1 + x2 + x3 ≤ 2, x1 - x3 = 0.5, x2 = 2.5
# (infeasible for x ≥ 0)
A_ub = np.array([[1.0, 1.0, 1.0]])
b_ub = np.array([2.0])
A_eq = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
b_eq = np.array([0.5, 2.5])
for label, kw in [("x ≥ 0 (default)       ", dict()),
                  ("x2 ≤ 2, x3 = 0.25     ",
                   dict(bounds=[(0, None), (0, 2), (0.25, 0.25)])),
                  ("x ≥ 0, free slack     ", dict(slack_sign=False)),
                  ("x unbounded, s ≥ 0    ", dict(non_negative=False))]:
    model = lppinv(A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, **kw)
    x = model.x.ravel()
    print(f"{label}: x = {np.round(x, 4)}, s = {model.y[0, 0]:7.4f}, "
          f"rho = {model.rho:.4f}")
    print(f"{'':24}A_ub @ x = {(A_ub @ x)[0]:.4f}, "
          f"A_eq @ x = {np.round(A_eq @ x, 4)}")
```

Output:

```text
x ≥ 0 (default)       : x = [0.1667 2.1667 0.    ], s =  0.0000, rho = 0.5774
                        A_ub @ x = 2.3333, A_eq @ x = [0.1667 2.1667]
x2 ≤ 2, x3 = 0.25     : x = [0.25 2.   0.25], s =  0.0000, rho = 0.8660
                        A_ub @ x = 2.5000, A_eq @ x = [0. 2.]
x ≥ 0, free slack     : x = [0.5 2.5 0. ], s = -1.0000, rho = 0.0000
                        A_ub @ x = 3.0000, A_eq @ x = [0.5 2.5]
x unbounded, s ≥ 0    : x = [-0.   2.5 -0.5], s =  0.0000, rho = 0.0000
                        A_ub @ x = 2.0000, A_eq @ x = [0.5 2.5]
```

- **x ≥ 0.** The three rows cannot all be met (x2 = 2.5 and x1 ≥ 0.5 exceed the sum of 2), and the misfit is shared by the rows (ρ > 0).
- **Bounds.** An upper bound x2 ≤ 2 and a fixed value x3 = 0.25 (lo = hi) are met exactly, restrict the solution further and increase ρ.
- **`slack_sign=False`.** The slack of the inequality row is free (s < 0), so the row imposes no restriction and the equalities are met exactly.
- **`non_negative=False`.** Without the default non-negativity, the constraints are feasible with x3 < 0 (the printed −0. is a rounded zero).

### 4. Step 2 and α

A 3 × 3 table with inconsistent row and column sums shows that every α attains the same ρ and only selects among the equally well-fitting solutions ([Step 2](#step-2-convex-correction)).

```python
import numpy as np
from lppinv import lppinv

# Step 2: α selects among the equally well-fitting solutions (x ≥ 0,
# inconsistent rows)
# x = vec(X), X ∈ ℝ^{3×3}: row sums [1, 10, 10] and column sums
# [1, 10, 11] (21 vs 22), trace(X) ≤ 5
A_eq = np.vstack([np.kron(np.eye(3), np.ones((1, 3))),  # row sums
                  np.kron(np.ones((1, 3)), np.eye(3))])  # column sums
b_eq = np.array([1.0, 10.0, 10.0, 1.0, 10.0, 11.0])
A_ub = np.eye(3).reshape(1, -1)  # trace
b_ub = np.array([5.0])
for alpha in (0.0, 0.5, 1.0):  # Lasso, Elastic Net, Ridge
    model = lppinv(A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, alpha=alpha)
    print(f"alpha = {alpha}: rho = {model.rho:.4f}, "
          f"residual = {model.residual:.4f}, "
          f"solver = {model.status['solver']}, "
          f"final = {model.status['final']}")
    print(np.round(model.x.reshape(3, 3), 4))
print("trace slack s =", round(float(model.y[0, 0]), 4))
try:
    lppinv(A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, alpha=[0.0, 1.0])
except Exception as e:
    print(f"{type(e).__name__}: {e}")
```

Output:

```text
alpha = 0.0: rho = 0.4082, residual = 0.4082, solver = CLARABEL, final = optimal
[[0.     0.492  0.6747]
 [0.4142 2.2969 7.4556]
 [0.4191 7.0444 2.7031]]
alpha = 0.5: rho = 0.4082, residual = 0.4082, solver = CLARABEL, final = optimal
[[0.     0.4167 0.75  ]
 [0.4167 2.3333 7.4167]
 [0.4167 7.0833 2.6667]]
alpha = 1.0: rho = 0.4082, residual = 0.4082, solver = OSQP, final = optimal
[[0.     0.4167 0.75  ]
 [0.4167 2.3333 7.4167]
 [0.4167 7.0833 2.6667]]
trace slack s = 0.0
LPPinvInputError: alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0.
```

The smallest achievable residual under x ≥ 0 and trace(X) ≤ 5 is ρ = 0.4082, attained for every α (`residual` = `rho`).

- α only selects by the L1 and/or L2 distance to the unbounded anchor `zhat0`. For α = 0, this problem has many minimizers with the same L1 distance (15.3889, which the Elastic Net and Ridge solutions also attain), and the solver returns one of them: the printed Lasso table is one possible solution and can differ between pyclsp versions, solvers and platforms, while ρ and the L1 distance do not.
- A list of α values raises an *LPPinvInputError*.

### 5. Reading the Results

The status, the two steps, the summary and the bootstrap t-test of a fit with one infeasible inequality row.

```python
import numpy as np
from lppinv import lppinv

# Reading the results: status, Step 1 vs Step 2, summary and a bootstrap t-test
seed = 123456789
rng = np.random.default_rng(seed)
A_ub = np.abs(rng.normal(size=(10, 40)))  # A_ub @ x ≥ 0 for x ≥ 0
b_ub = rng.uniform(1.0, 2.0, size=10)
A_eq = rng.normal(size=(5, 40))
b_eq = A_eq @ rng.uniform(0.0, 1.0, size=40)  # consistent with x ≥ 0
b_ub[0] = -1.0  # infeasible first row
model = lppinv(A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq)

# results
for key in ("step1", "final", "solver", "bound_error"):
    print(f"{key:12}: {model.status[key]}")
print("rho =", f"{model.rho:.6f}", " residual =", f"{model.residual:.6f}")
print("||zhat|| (Step 1) =", f"{np.linalg.norm(model.zhat):.6f}",
      " ||z|| (Step 2) =", f"{np.linalg.norm(model.z):.6f}")
print("violation of the first row:",
      f"{(A_ub[0] @ model.x.ravel() - b_ub[0]):.6f}")

model.summary(display=True)

print("  Bootstrap t-test:")
for kw, val in model.ttest(sample_size=30, seed=seed).items():
    print(f"    {kw}: {float(val):.6f}")
```

Output:

```text
step1       : converged
final       : optimal
solver      : OSQP
bound_error : 0.0
rho = 2.528664  residual = 2.528664
||zhat|| (Step 1) = 2.569309  ||z|| (Step 2) = 2.569309
violation of the first row: 1.647750
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               True
  Regularization (α):           1.0000
  Bounds (x):                 [0, inf]
  Slack sign (S ≥ 0):             True
  Column scaling:                False
  Fixed variables:                  40

Numerical Stability:
  kappaC:                       7.5963
  kappaB:                       1.0000
  kappaA:                       7.5963
  rank:                             15

Goodness of Fit:
  r2_partial:                      nan
  nrmse:                        0.4163
  nrmse_partial:                   nan
  z_lower:        min=   -2.6072  max= 0.000e+00  mean=   -0.2272  sd=    0.5857
  z_upper:        min= 0.000e+00  max=    5.6499  mean=    0.4923  sd=    1.2692
  x_lower:        min=   -1.9523  max= 0.000e+00  mean=   -0.0894  sd=    0.3382
  x_upper:        min= 0.000e+00  max=    4.2307  mean=    0.1937  sd=    0.7329
  y_lower:        min=   -2.6072  max= 0.000e+00  mean=   -0.7784  sd=    0.9746
  y_upper:        min= 0.000e+00  max=    5.6499  mean=    1.6868  sd=    2.1119
  Bootstrap t-test:
    p_one_left: 0.184626
    p_one_right: 0.815374
    p_two_sided: 0.369252
    nrmse: 0.416338
    mean_null: 0.429501
    std_null: 0.079046
    failures: 0.000000
```

Since `A_ub` @ x ≥ 0 for x ≥ 0, the first row (≤ −1) cannot be met: it is violated in least squares, and the other rows are traded off against it, so ρ > 0.

- **Status.** `model.status` is the reliable way to check a fit programmatically (its keys are listed under [User Reference](#user-reference)). Here Step 1 converged; Step 2 was solved and verified; the bounds hold exactly (`bound_error` = 0). The equal norms show that Step 2 leaves the Step 1 estimate unchanged here.
- **Summary.** *Fixed variables* counts the components of z = (x, s) in the final working set of Step 1 ([Step 1](#step-1-bounded-least-squares)); the goodness-of-fit statistics refer to the constraint rows (there are no model rows, so `r2_partial` and `nrmse_partial` are *nan*).
- **t-test.** The bootstrap t-test compares the observed NRMSE with the mean of NRMSE values from resampled residuals; see the pyclsp README for its interpretation.

## User Reference

For the details of the estimator, its configuration options and its implementation, see the [pyclsp module](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming"), on which LPPinv is based, and the docstring of `lppinv()`.

**Condition numbers.** For cross-platform reproducibility, all CLSP implementations use a condition number function based on the singular values above the relative cutoff `cond_tolerance`, i.e. above the absolute threshold `cond_tolerance` · σ_max. The condition numbers do not depend on `rcond`.

```python
lppinv(c, A_ub, b_ub, A_eq, b_eq, non_negative, bounds, replace_value,
       tolerance, cond_tolerance, slack_sign, **kwargs)
```

**LPPINV Parameters:**

`c` : *array_like* of shape *(p,)*, optional<br>
Objective function coefficients. Accepted for API parity with `scipy.optimize.linprog`; not used by CLSP (the objective is not optimized, see [LPPinv versus an LP Solver](#lppinv-versus-an-lp-solver)).

`A_ub` : *array_like* of shape *(i, p)*, optional<br>
Matrix for inequality constraints `A_ub @ x <= b_ub`. Each row receives a slack variable s_i (S_ii = +1).

`b_ub` : *array_like* of shape *(i,)*, optional<br>
Right-hand side vector for inequality constraints. Rows with +inf impose no restriction and are dropped; −inf raises an *LPPinvInputError* (no x satisfies `A_ub[i] @ x <= -inf`); NaN values raise a *CLSPError*.

`A_eq` : *array_like* of shape *(j, p)*, optional<br>
Matrix for equality constraints `A_eq @ x = b_eq`.

`b_eq` : *array_like* of shape *(j,)*, optional<br>
Right-hand side vector for equality constraints. ±inf raises an *LPPinvInputError*; NaN values raise a *CLSPError*.

`non_negative` : *bool*, default = *True*<br>
If *True*, a missing (*None*) lower bound is replaced by 0, and negative bounds raise an *LPPinvInputError*. If *False*, no default nonnegativity is applied.

`bounds` : *sequence* of *(low, high)*, optional<br>
Bounds on variables, passed to CLSP as `bounds` and enforced exactly in both steps (bounded-variable least squares in Step 1, constraints in Step 2). *None* (or ±*np.inf*) denotes an unbounded side; low = high fixes a variable; low ≤ high is required. If *None*, the bounds default to *(0, None)* for each variable (non-negativity) or, with `non_negative=False`, to no bounds.
- **Forms.** A single pair *(low, high)* (a tuple, a list or a 1-D array of two scalars or *None*) is applied to all variables; a list (or tuple) of *(low, high)* pairs or an array of shape (p, 2) gives one pair per variable (or a single pair).
- **Pairs.** Each pair must contain two real scalars or *None* (a *bool* counts as 0 or 1). Malformed pairs, including zero-dimensional or nested matrix elements and non-numeric endpoints, raise an *LPPinvInputError* ("Each bounds element must be a (low, high) pair."), and so does an endpoint too large for a float (e.g. 10**400: "bounds must be numbers within the float range.").
- **Empty sequences** (`[]`, `()` or an empty array) are rejected with an *LPPinvInputError*, even with `non_negative=False`; use *None* for default bounds.

`replace_value` : *float* or *None*, default = *np.nan*<br>
Final replacement value for any cell in the returned CLSP.x that violates the specified bounds by more than the given tolerance. The bounds are enforced exactly by CLSP, so this is only a safeguard (`model.status["bound_error"]` reports the largest bound violation, 0 in practice). If *None*, no cell is replaced (as in pytmpinv).

`tolerance` : *float*, default = *square root of machine epsilon*<br>
Tolerance of CLSP (passed as `tolerance`: the bound and KKT tolerances of the bounded first step and the bound tolerance of the second-step verification, tol_v = sqrt(`tolerance`) · s_u, where s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞) is the scale of the unknowns) and of the bounds in `replace_value`. *None* also gives the default.

`cond_tolerance` : *float* or *None*, default = *None*<br>
Singular-value cutoff for the custom condition number function. If *None*, the implementation uses an internal relative cutoff of `1e-14`.

`slack_sign` : *bool*, default = *True*<br>
If *True*, the slacks of the inequality rows must be ≥ 0 (pyclsp's `slack_sign`), so that each row `A_ub[i] @ x <= b_ub[i]` is free on its feasible side and a least-squares row on its infeasible side. If *False*, the slacks are free and the inequality rows impose no restriction (Example 3).

Please note that either `A_ub` and `b_ub` or `A_eq` and `b_eq` must be provided.

**CLSP Parameters** (passed via `**kwargs` to `CLSP.solve()`; see the pyclsp README):<br>
`r` : *int*, default = *1*<br>
Number of refinement iterations. Since LPPinv has no model rows (`M`), the refinement has no effect (`model.r` = 1).

`Z` : *np.ndarray* or *None*, default = *None*<br>
A symmetric idempotent matrix (projector) on z = (x, s) for the Bott–Duffin inverse, of size (p + i) × (p + i) (after dropping the rows with `b_ub` = +inf). With bounds or signed slacks, `Z` must be diagonal (0/1), and the coordinates excluded by `Z` must admit 0.

`rcond` : *float* or *bool*, default = *False*<br>
Relative cutoff on the singular values of `A`·`Z`, which defines `A`_k (used in both steps). *False*: sqrt(max(`A`.shape) · eps); *True*: `tolerance`; a float: the given cutoff. A discarded singular value is treated as an exact zero.

`iteration_limit` : *int*, default = *50*<br>
Maximum number of passes of the bounded first step, after which scipy's BVLS is used.

`final` : *bool*, default = *True*<br>
If *True*, the second step is solved ([Step 2](#step-2-convex-correction)). If *False*, `z` = `zhat`.

`alpha` : *float* or *None*, default = *None*<br>
Regularization parameter (weight) in the final convex program, a single value in [0, 1]:<br>
- `α = 0`: Lasso (L1 norm)<br>
- `α = 1`: Tikhonov Regularization/Ridge (L2 norm)<br>
- `0 < α < 1`: Elastic Net, whose effect depends on the units of x (see the limitations of pyclsp)<br>
If *None*, α = 1: the solution is then unique and, for `Z` = I, the minimum-norm point (x, s) among the bounded least-squares solutions. A *list*, *tuple* or *np.ndarray* raises an *LPPinvInputError* (all α attain the same residual, so there is nothing to select by NRMSE); NaN, inf, non-numeric and out-of-range values raise a *CLSPError*.

`scale` : *bool*, default = *False*<br>
If *True*, the columns of `A`·`Z` are equilibrated in both steps (the minimum-norm selection is then made in the scaled variables). Requires a diagonal (0/1) `Z`.

`solver`, other keyword arguments : optional<br>
CVXPY solver (default: CLARABEL for α < 1, OSQP for α = 1 with a CLARABEL retry) and solver options for the second step.

The keyword arguments `problem`, `C`, `S`, `M` and `b` are ignored, since LPPinv builds the canonical form itself.

**Returns:**
*CLSP*<br>
The fitted CLSP object (see the pyclsp README for all attributes and methods). Selected attributes:

`model.x`             : *np.ndarray*<br>
`p × 1` vector of the variables x.

`model.y`             : *np.ndarray*<br>
vector of the slacks s of the inequality rows (s = `b_ub` − `A_ub` @ x up to the misfit of the rows; empty without `A_ub`).

`model.z`, `model.zhat`, `model.zhat0` : *np.ndarray*<br>
final solution z = (x, s), first-step (bounded least-squares) estimate and unbounded first-step estimate `A`_k⁺`b` (the anchor of the second step).

`model.A`, `model.b`  : *np.ndarray*<br>
canonical matrix [`A_ub` | I; `A_eq` | 0] and right-hand side [`b_ub`; `b_eq`] (without the dropped rows).

`model.x_lb`, `model.x_ub`, `model.bounds`, `model.slack_sign` : *np.ndarray*, *list*, *bool*<br>
bounds on x as applied (-inf/inf if unbounded) and as passed to CLSP; sign restriction of the slacks.

`model.rho`, `model.residual` : *float*<br>
smallest residual norm ‖`b` − w*‖₂ under the bounds on the system retained by the cutoff `rcond` (0 if the constraints are feasible within the numerical rank of `A`; the original constraints can be feasible with ρ > 0, see [Limitations](#limitations); *None* if `final` is *False*), and residual norm ‖`b` − `A``z`‖₂ of the returned z on the original rows.

`model.status`        : *dict*<br>
statuses of the last solve: the outcome of the bounded first step (`"step1"`), the source of w* (`"rho"`), the outcome and solver of the second step (`"final"`, `"solver"`, `"retry"`, `"polish"`), the bound tolerance of the verification (`"tol_v"`; the equality rows are verified against sqrt(`tolerance`)·f, see the pyclsp README), the achieved errors (`"kkt_error"`, `"bound_error"`, `"eq_error"`) and `"scale"` (Example 5).

`model.fixed`, `model.fixed_at`, `model.rank`, `model.sv_discarded` : *np.ndarray*, *int*<br>
components of z in the final working set of the first step (fixed at a bound; a free component can also end at a bound, see [Step 1](#step-1-bounded-least-squares)) and the pass of fixing, effective rank of `A`·`Z` and discarded singular values.

`model.kappaC`, `model.kappaB`, `model.kappaA` : *float*<br>
spectral κ() for the constraint rows, for *B* = `A`*C_canon*⁺ and for `A` (without model rows, `A` consists of the constraint rows only).

`model.nrmse`, `model.z_lower`, `model.z_upper`, `model.x_lower`, `model.x_upper`, `model.y_lower`, `model.y_upper` : *float*, *np.ndarray*<br>
NRMSE of the constraint rows and heuristic condition-weighted sensitivity bands (`nrmse_partial` and `r2_partial` are *nan* without model rows).

The methods `model.summary()`, `model.corr()` (row-deletion diagnostics of the constraint rows) and `model.ttest()` are available. `model.cv_alpha()` is not informative for LPPinv, since it holds out model rows, which LPPinv does not have; it returns α = 1 with a *RuntimeWarning*.

**Errors:**<br>
An *LPPinvInputError* (`lppinv.lppinv.LPPinvInputError`) is raised

- if no complete constraint set (`A_ub`, `b_ub`) or (`A_eq`, `b_eq`) is given, if a matrix and its right-hand side have different numbers of rows, or `A_ub` and `A_eq` different numbers of columns, or if no row with a finite right-hand side remains;
- if a `bounds` element is not a (low, high) pair, or the number of bounds is neither 1 nor the number of variables; for negative bounds with `non_negative=True`;
- for `b_ub` = −inf or an infinite `b_eq`; for a list, tuple or array of α; if `non_negative` or `slack_sign` is not *True*/*False*, or `replace_value` is not *None* or a number;
- if `A_ub`, `b_ub`, `A_eq` or `b_eq`
  - is not a real numeric array of at most 2 dimensions (e.g. ragged or complex);
  - contains masked entries of an *np.ma* array ("… must not contain masked (missing) values."; `np.asarray()` would use their hidden values) or dates or times (*datetime64*, *timedelta64* or *datetime* objects; "… must be numeric, not a date or time (convert it to numbers explicitly)."), which would become their days or seconds since 1970, both also inside lists, tuples and object arrays;
  - is a list or object array that contains itself ("… must not contain itself (a cyclic list or array)."; a row repeated without a cycle is accepted);
  - has a conversion method (e.g. `__array__`) that raises an exception ("… could not be converted to a numeric array (…)."; the exception is the `__cause__`).

Errors detected by pyclsp (e.g. low > high in `bounds`, NaN entries, an invalid scalar α, an invalid `Z` or a `solver` that is not one string: "solver must be None or the name of a CVXPY solver (a string).") raise a *CLSPError* (`clsp.errors.CLSPError`).

## Warnings and Troubleshooting

LPPinv issues no warnings of its own: the *RuntimeWarning*s of a fit come from pyclsp, i.e. from

- a bounded first step that did not converge (scipy's BVLS is then used, `status["step1"]` = *'bvls fallback'*, or the last feasible point is kept) or
- a second step that fell back to `zhat` (`status["final"]` = *'fallback: \<reason\>'*).

See the section *Warnings and Troubleshooting* of the [pyclsp README](https://pypi.org/project/pyclsp/ "Convex Least Squares Programming") for their meaning and remedies (e.g. `scale=True` for columns of very different magnitude, another `solver`, a larger `iteration_limit` or `rcond`). The reliable way to check a fit programmatically is `model.status` (Example 5); `warnings.simplefilter("error", RuntimeWarning)` turns the warnings into exceptions.

## Limitations

- **The objective is not optimized.** `c` is accepted for API parity with `scipy.optimize.linprog` but is not used: for constraints feasible within the numerical rank of `A`, LPPinv returns the minimum-norm feasible point (α = 1) or the feasible point closest to the anchor `zhat0` in the L1/L2 sense (α < 1), not the optimum of the LP ([Quick Start](#quick-start), [LPPinv versus an LP Solver](#lppinv-versus-an-lp-solver)). For the LP optimum, use an LP solver.
- **Soft constraint rows.** The inequality and equality rows are least-squares rows: for infeasible constraints, they are traded off against each other. Individual rows may still be met exactly (Example 2); a hard-constraint mode is not implemented in pyclsp. Only the bounds on x and the signs of the slacks are enforced exactly. A large row weight approximates a hard row at the cost of a larger κ(`A`).
- **Numerical rank.** All steps use `A`_k: a direction of `A` discarded by the cutoff `rcond` is treated as an exact zero, and ρ is the smallest residual only within the numerical range of `A`. A feasible but ill-conditioned system can therefore be returned with ρ > 0. Check the residuals of the original rows (`model.residual`): of the equalities, and the positive parts of the violations of the inequalities.
  - With `A_eq` = diag(1, 10⁻⁹) and `b_eq` = (1, 2), the default fit is x = (1, 0) with ρ = 2 and the status *'optimal'*, although x = (1, 2·10⁹) is feasible (here, `rcond=0` or `scale=True` recovers it, with other implications for other data).
- **The norm includes the slacks.** The minimum-norm selection of Step 2 (α = 1) minimizes ‖x‖² + ‖s‖², not ‖x‖² alone, so the result depends on how the inequality rows are scaled (with `scale=True`, it is made in the scaled variables).
- **Accuracy of Step 2.** The second step is verified to the tolerance tol_v = sqrt(`tolerance`) · s_u (feasibility, not optimality); values near an active bound may differ from the exact minimizer of Step 2 by a small multiple of the solver tolerance.
- **No model rows.** LPPinv has no model rows, so `r` > 1, `nrmse_partial`, `r2_partial`, `ttest(partial=True)` and `cv_alpha()` have no effect or are not informative.
- **Dense linear algebra.** All matrices are dense, every solve computes an SVD of the (i + j) × (p + i) canonical matrix and passes it to CVXPY, so time and memory grow quickly with the number of variables (see the pyclsp README for indicative timings).

## Citing

If you use LPPinv in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`lppinv.__version__`):

pylppinv, version 5.1.0: Linear Programming via Regularized Least Squares [Python package]. [https://github.com/econcz/pylppinv](https://github.com/econcz/pylppinv)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@software{pylppinv,
  title   = {pylppinv: Linear Programming via Regularized Least Squares},
  version = {5.1.0},
  url     = {https://github.com/econcz/pylppinv}
}
```

## Acknowledgements

The preparation of versions 5.0.0, 5.0.1 and 5.1.0 — code changes, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License

MIT License — see the [LICENSE](https://github.com/econcz/pylppinv/blob/main/LICENSE) file.
