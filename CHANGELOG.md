# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/). Earlier versions are listed as published on PyPI, with their release dates; changes made between two releases are listed under the later one. Versions 0.3.0 to 0.4.2 were published under the name `lppinv`.


## [5.1.2] – 2026-12-11

### Documentation

- The README and the package docstring name the implementations in R (rlppinv), Julia (LPPinv.jl), MATLAB (mlppinv, mlppinvl2) and Stata (lppinv, lppinvl2), as their documentation names this package. The code is unchanged.


## [5.1.0] – 2026-12-04

### Changed

- Requires pyclsp ≥ 5.1.0 (componentwise tolerances, connected blocks, range-safe norms; see its changelog).
- Documentation: the Lasso table (α = 0) of README Example 4 is one of many tables with the same, smallest L1 distance to the anchor (also attained by the Elastic Net and Ridge tables), and the solver returns one of them; the README now says so, and prints the table that pyclsp returns after its unreleased Step 2 changes, instead of suggesting that α = 0 selects a different fit. Found in an external review.

### Fixed

- A bound too large for a float (e.g. `bounds=[(0, 10**400)]`) raised an *OverflowError* in CLSP; it now raises an *LPPinvInputError* ("bounds must be numbers within the float range."). Found in an external review.

## [5.0.1] – 2026-12-02

Version 5.0.1 fixes the defects found in an external review of version 5.0.0.

### Changed

- Documentation: the README (restructured, with a short overview of how LPPinv works before the details), the docstrings and the comments were fact-checked and restyled (shorter paragraphs and lists); the whitespace of the code was tidied, and the code, the comments and the README example code are wrapped at 80 characters. No change in behavior.

### Fixed

- Documentation: the feasibility of the constraints is qualified by the numerical rank of `A` (new limitation "Numerical rank": a feasible but ill-conditioned system can be returned with ρ > 0 and the status *'optimal'*). Found in an external review.
- Documentation: ρ = 0 refers to the system retained by the cutoff `rcond`; `fixed` is the final working set of Step 1 (a free variable can also end at a bound); an LP solver does not fail on an underdetermined problem: it optimizes `c` over the feasible set (an underdetermined LP can have a unique optimum, or none if the objective is unbounded on the feasible set), whereas LPPinv fits the constraint rows and uses its norm criterion to select a solution. Found in an external review.
- Requires pyclsp ≥ 5.0.1.
- Documentation: an LP solver optimizes `c` over the feasible set (an underdetermined LP can have a unique optimum), whereas LPPinv fits the constraint rows and uses its norm criterion to select a solution. Found in a second external review.

## [5.0.0] – 2026-11-23

Version 5.0.0 adapts LPPinv to pyclsp 5.0.0. The preparation of version 5.0.0 — code changes, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `slack_sign` parameter of `lppinv()` (default *True*): the slacks of the inequality rows (`A_ub` @ x + s = `b_ub`) must be ≥ 0, passed to pyclsp as `slack_sign`, so that each row `A_ub[i] @ x <= b_ub[i]` is free on its feasible side and a least-squares row on its infeasible side; *False* leaves the slacks free.
- Pass-through of the pyclsp 5.0.0 options of `CLSP.solve()` via `**kwargs`, documented in the docstring and the README: `r`, `Z`, `rcond`, `iteration_limit`, `final`, `alpha` (a single value), `scale`, `solver` and CVXPY solver options. The new pyclsp attributes (`zhat0`, `rho`, `residual`, `status`, `fixed`, `fixed_at`, `rank`, `sv_discarded`, `x_lb`, `x_ub`) are available on the returned object.
- *LPPinvInputError* for a list, tuple or array of `alpha` ("alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0.") and for a problem without any row with a finite right-hand side.
- Test suite `tests/test_lppinv.py` (feasible and infeasible LP-type problems, equality-only problems, bounds and slack signs, `alpha` validation, a comparison of the bounded first step with `scipy.optimize.lsq_linear(..., method="bvls")` on the same canonical system, pass-through of the options; runs under pytest or as a script, against the installed package with `LPPINV_TEST_INSTALLED=1`, with a pyclsp source tree prepended by `CLSP_SRC=<path>`), including regression tests for empty bounds with either value of `non_negative`, malformed nested NumPy arrays and nonnumeric endpoints, and the fitted values and limits under the supported bounds formats.
- CI: a `test` job (Python 3.11 and 3.12) in the PyPI workflow, on which the release build depends, and a `tests.yml` workflow (push and pull request; Python 3.11, 3.12 and 3.13) that builds the wheel and runs the tests against the installed wheel. Both require pyclsp 5.0.0 on PyPI.
- Full MIT license text in `LICENSE` (previously only the title line).
- `CHANGELOG.md`; README sections on how LPPinv works (canonical form, Step 1, Step 2), six runnable examples with their output, an extended parameter and attribute reference, warnings and troubleshooting, limitations, and citation. The README links to `CHANGELOG.md` and `LICENSE` on GitHub (so that the links also work on PyPI), and the project URLs include the changelog.

### Changed

- Requires numpy ≥ 2.0, the minimum of cvxpy ≥ 1.8.1 (the declared numpy ≥ 1.24 could not be installed together with it); the README notes the spurious *RuntimeWarning*s of the NumPy 2.0 and 2.1 wheels on macOS. Error messages end with a period ("A_ub and b_ub must have the same number of rows: … vs ….", and through pyclsp 5.0.0). Found in an external review.
- Bounds on x (including the default non-negativity) are passed to pyclsp as native `bounds` and enforced exactly in both steps (bounded-variable least squares in Step 1, constraints in Step 2), instead of 2·p additional constraint rows (x + s = ub, x − s = lb) with free slacks.
- The canonical form contains only the rows of `A_ub` and `A_eq`: `A` = [`A_ub` | I; `A_eq` | 0], `b` = [`b_ub`; `b_eq`], and `model.y` holds only the slacks of the inequality rows.
- A tuple `bounds` is read as a single (low, high) pair only if it has two entries that are *None* or real numbers; a missing lower bound is replaced by 0 if `non_negative` is *True* before the bounds are passed to pyclsp.
- `replace_value` is a safeguard only: it is applied to the cells of x outside `model.x_lb`/`model.x_ub` by more than `tolerance`, which no longer occurs, since the bounds are enforced exactly.
- `tolerance` is passed to pyclsp, where it also sets the bound and KKT tolerances of the bounded first step and the verification tolerance of the second step.
- Only rows with `b_ub` = +inf are dropped (with their slacks), as restrictions without effect; NaN values are passed to pyclsp, which raises a *CLSPError*. Before 5.0.0, the rows with ±inf served as the absent sides of the bound rows; with native bounds, this reason no longer applies.
- The keyword arguments `problem` and `M` are ignored (as `C`, `S` and `b`), since LPPinv builds the canonical form itself.
- Docstring and README state that the rows are least-squares rows (only the bounds and the signs of the slacks are hard), that the objective `c` is not optimized, and that the default result (α = 1) is the minimum-norm point (x, s) among the bounded least-squares solutions.
- Requires Python ≥ 3.11 and pyclsp ≥ 5.0.0; classifiers for Python 3.11, 3.12 and 3.13.
- Version 5.0.0 in `pyproject.toml` and `lppinv/__init__.py`.

### Fixed

- README: on PyPI, the placeholder of the status template *'fallback: \<reason\>'* was removed as an HTML tag (it is now escaped). Found in an external review.
- Through pyclsp 5.0.0: the α = 1 polish accepted a point with a larger objective than the verified solver solution (with the PyPI wheels on macOS, a bounded problem with two almost equal columns of `A_eq` gave a worse estimate, reported as *'optimal'*); it is now rejected. With SciPy 1.13 (within the supported range), variables that are all fixed by `bounds` (e.g. `bounds=(0, 0)`) raised an untyped *ValueError* ("Internal work array size computation failed: -10"); they now return the fixed values. Found in an external review.
- A list or object array that contains itself (an object array `o` with `o[0] = o` as `b_eq`) was walked forever by the check of masked entries and dates; it now raises an *LPPinvInputError* ("b_eq must not contain itself (a cyclic list or array)."), while a row repeated without a cycle is accepted. Found in an external review.
- A masked `b_eq` inside a list (`b_eq=[np.ma.array([99, 2], mask=[1, 0])]`) gave x = (99, 2), and dates inside a list or an object array became days since 1970; the checks now apply at any depth of lists, tuples and object arrays of `A_ub`, `b_ub`, `A_eq` and `b_eq`. A conversion method that raises an exception (e.g. `__array__`) now raises an *LPPinvInputError* ("b_eq could not be converted to a numeric array (…).") with the original exception as its `__cause__`. Found in an external review.
- `tolerance=None` raised a *TypeError* in the bound check of `replace_value`, a masked `b_eq` (*np.ma*) was used with its hidden value (a masked 99 gave x = (99, 2)), and dates (*datetime64*, *timedelta64*) became their days or seconds since 1970. `tolerance=None` is now the default, and masked entries and dates in `A_ub`, `b_ub`, `A_eq` and `b_eq` raise an *LPPinvInputError* ("b_eq must not contain masked (missing) values.", "b_eq must be numeric, not a date or time (convert it to numbers explicitly)."). Through pyclsp 5.0.0, an array of solvers raises a *CLSPError* instead of NumPy's *ValueError*, and Step 2 stays in the subspace of a `Z` passed in `**kwargs` (the excluded coordinates are exactly 0). Found in an external review.
- Through pyclsp 5.0.0, the bound tolerance of Step 1 and the equality rows of Step 2 follow the units of `A_ub` and `A_eq` as well as those of `b_ub` and `b_eq`: with `A_eq` = [[2, 2, 1], [−1, −1, 0]]·10⁹, `b_eq` = (−3, 2)·10⁹ and −0.3 ≤ x ≤ 0.9, x was (−0.3, −0.3, 0.9) with a *RuntimeWarning* instead of (−0.3, −0.3, −0.3), and in units of 10⁶, Step 2 could return a suboptimal point as *'optimal_inaccurate'*. The Lasso example of the README (α = 0, a non-unique minimizer) now returns another solution with the same objective, as in rlppinv. Through pyclsp 5.0.0, `m`, `p`, `Q` and the `threshold` of `model.corr()` are validated, and `b` = 0 gives unbounded sensitivity bands instead of *NaN*. Found in an external review.
- Through pyclsp 5.0.0, `model.summary(display=…)` accepts only *True*, *False*, 0 or 1 (else a *CLSPError* "display must be True or False."): an array raised NumPy's *ValueError*, and *np.nan* or a string such as *"no"* printed the summary. Found in a rerun of an external stress test.
- Through pyclsp 5.0.0, a `tolerance` given as a `fractions.Fraction` is stored as a *float* (it raised NumPy's *TypeError* in the fit).
- Through pyclsp 5.0.0: bounds that no Step 2 minimizer can reach (e.g. an upper bound of 10¹²) are no longer passed to the solver, whose accuracy they degraded, and α = 0 is solved with CLARABEL instead of ECOS, which was inaccurate on columns of order 10⁻⁶; the Lasso example of the README (non-unique minimizer) now prints the matrix of the rlppinv README. Found in a rerun of an external stress test.
- Through pyclsp 5.0.0, a boolean `alpha` raises a *CLSPError* (as in rlppinv), and so do nested, zero-dimensional or boolean candidates `alphas` of `model.cv_alpha()`, previously flattened or read as 1.0; the README notes that the effect of 0 < α < 1 depends on the units of x (see the limitations of pyclsp).
- `replace_value=10**400` raised an *OverflowError* when it was assigned; it now raises an *LPPinvInputError* ("replace_value must be None or a number."). Through pyclsp 5.0.0, Step 2 also checks its equality error in the units of z (see the pyclsp changelog). Found in an external stress test.
- Complex `A_ub`, `b_ub`, `A_eq` or `b_eq` were made real with a *ComplexWarning*, and integers too large for a float raised an *OverflowError*; they now raise an *LPPinvInputError* ("A_eq must be real, not complex."). Found in a fourth external review.
- Through pyclsp 5.0.0: the bound tolerances of Steps 1 and 2 and the residual-sign cutoff of `r` > 1 follow the scale of the problem, so that a common rescaling of `A_ub`, `A_eq`, `b_ub` and `b_eq` no longer changes the estimate for `r` = 1 (without `scale`, and with `scale=True` for α = 0 and α = 1); a Step 2 result worse than the Step 1 point is rejected, and the default ECOS is retried with CLARABEL; see the pyclsp changelog. The README Lasso example (α = 0) returns another of the equally optimal solutions.
- Non-numeric, ragged or 3-D `A_ub`, `b_ub`, `A_eq` or `b_eq` raised numpy's *ValueError*, and a scalar `A_ub` or `A_eq` an *IndexError*; a scalar is now one row with one variable (as in rlppinv), and the others raise an *LPPinvInputError* ("A_ub must be a numeric array (not ragged).", "A_eq must have at most 2 dimensions, got 3."). Found in external reviews.
- A non-numeric `replace_value` raised numpy's *ValueError* after the estimation, and an array for `non_negative` or `slack_sign` an ambiguous truth-value *ValueError*; they now raise an *LPPinvInputError* ("replace_value must be None or a number.", "non_negative must be True or False."). Through pyclsp 5.0.0, the KKT check of the bounded Step 1 is weighted by the column lengths (the README prints the weighted `kkt_error`). Found in a third external review.
- Through pyclsp 5.0.0: constraints in small units (e.g. s·x₁ − s·x₂ = 0 with s = 10⁻¹⁰ and bounds 1 ≤ x₁ ≤ 2, 0 ≤ x₂ ≤ 2) could return a wrong estimate, here (1, 0) instead of (1, 1), with status *'optimal'*; see the pyclsp changelog. A regression test covers the three α regimes.
- The slacks of the inequality rows were unrestricted, so that `A_ub` @ x ≤ `b_ub` was not a one-sided restriction.
- Empty bounds sequences could disable default non-negativity; they now raise an *LPPinvInputError*. Malformed nested NumPy arrays and nonnumeric endpoints now raise the same typed input error as other malformed bound pairs.
- Bounds were only soft rows, so the estimate could violate them and the violating cells were replaced by `replace_value` (NaN by default) in `model.x` (but not in `model.z`).
- A tuple of (low, high) pairs, e.g. `((0, 1), (0, 2))`, was replicated as a single pair and raised an unrelated *TypeError*; a malformed `bounds` element (e.g. a scalar or a triple) raised an unrelated *TypeError* or *ValueError* (now an *LPPinvInputError* "Each bounds element must be a (low, high) pair.", as in rlppinv 3.0.0). A list or 1-D array of two scalars is read as one pair, and an array of shape (p, 2) as one pair per variable.
- NaN right-hand sides were dropped silently together with their rows.
- A problem in which all right-hand sides were infinite was passed to pyclsp without rows.
- Rows with `b_ub` = −inf (no x satisfies them) and equality rows with an infinite `b_eq` were dropped as if absent, so that an impossible constraint disappeared and the remaining rows could report a zero residual; they now raise an *LPPinvInputError*.
- A `problem` keyword argument raised an unrelated *TypeError* (multiple values for `problem`).
- `replace_value=None` set the cells of x outside their bounds to *NaN* (NumPy's conversion of *None* in a float array), unlike pytmpinv, where *None* means that no cell is replaced; *None* now leaves x unchanged (use `np.nan`, the default, for *NaN*), as `replace_value = NULL` in rlppinv 3.0.0. Found during the update of the Stata command `lppinv`.
- README: `tol_v` was called the verification tolerance; it is the bound tolerance of the verification, while the equality rows are verified against sqrt(`tolerance`)·f (as in the pyclsp README). Found in an external review.

### Removed

- Support for Python 3.10.
- The bound rows of the canonical form and the bounds in the right-hand side `b`.
- The selection of α by NRMSE (lists of candidates, the error rule for `alpha=None`), following pyclsp 5.0.0.

### Breaking

- Python ≥ 3.11, numpy ≥ 2.0 and pyclsp ≥ 5.0.0 are required.
- Different estimates for the same inputs: native bounds, signed inequality slacks and the absence of bound rows change x, and `A`, `b`, `y`, `C_idx`, `S_idx`, the condition numbers, NRMSE and the sensitivity bands refer to the rows of `A_ub` and `A_eq` only. The pyclsp 5.0.0 changes (Step 1 by one SVD with the cutoff `rcond` on the singular values of `A`·`Z`, Step 2 subject to `A`_k`z` = w* anchored at `zhat0`) apply as well.
- `alpha` given as a list, tuple or array raises an *LPPinvInputError*; `alpha=None` means α = 1.
- NaN right-hand sides raise a *CLSPError* instead of being dropped; `b_ub` = −inf and an infinite `b_eq` raise an *LPPinvInputError*.
- `slack_sign` is a new parameter after `cond_tolerance`: an eleventh positional argument binds to `slack_sign` instead of `*args`.

## [4.0.0] – 2026-06-06

- Bug fixes.
- Requires pyclsp ≥ 4.0.0.

## [2.0.0] – 2026-04-21

- Cross-platform condition-number tolerance in CLSP.
- Requires pyclsp ≥ 3.0.0 (pyclsp 3.x is not on PyPI; the first release that satisfies it is 4.0.0).

## [1.6.0] – 2026-01-29

- GitHub Actions workflow for PyPI publishing.

## [1.4.2] – 2025-12-31

- README: revised parameter reference and summary example.

## [1.3.2] – 2025-11-06

- Bug fixes and refreshed README.

## [1.3.0] – 2025-09-23

- `non_negative` flag and replacement of out-of-bound values.

## [1.0.4] – 2025-08-23 [YANKED]

- Complete redesign based on pyclsp.

## [0.4.2] – 2024-02-17

- README correction.

## [0.4.1] – 2024-02-17

- Bug fix.

## [0.4.0] – 2024-02-16

- Major update.

## [0.3.8] – 2022-02-06

- Bug fix in the calculation of the NRMSE.

## [0.3.7] – 2022-02-05

- MSE replaced by RMSE.

## [0.3.6] – 2021-12-19

- Terminology update: Relationship Matrix (RM) renamed Transaction Matrix (TM).

## [0.3.5] – 2021-06-14

- No change notes recorded.

## [0.3.4] – 2021-06-03

- Reverted the bug fix of 0.3.3.

## [0.3.3] – 2021-06-03

- Bug fix.

## [0.3.2] – 2021-05-30

- Update of the estimator.

## [0.3.1] – 2021-05-29

- README update.

## [0.3.0] – 2021-05-29

- Initial release.
