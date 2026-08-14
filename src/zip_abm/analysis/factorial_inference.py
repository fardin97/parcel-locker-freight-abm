"""Inference for balanced, fully within-subject factorial experiments.

The dissertation experiment reused the same random seeds in every policy cell.
Each seed is therefore a repeated-measures subject rather than an independent
row. This module implements the three inferential building blocks used by the
archived aggregate results:

* orthogonal repeated-measures tests for factorial effects;
* Greenhouse-Geisser correction for nonspherical within-seed covariance;
* exact paired sign-flip tests and Benjamini-Hochberg FDR adjustment.

No project data are embedded here. ``greenhouse_geisser_rm_test`` expects a
complete subject-by-cell matrix. Columns must follow the Cartesian product of
``level_counts`` in the supplied factor order, with the last factor changing
fastest. Missing or unbalanced panels are rejected rather than silently pooled.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, lgamma, log, log1p
from typing import Iterable, Literal, Sequence

import numpy as np


@dataclass(frozen=True)
class PairedContrastResult:
    """Summary of an exact paired randomization test."""

    n_pairs: int
    mean_difference: float
    p_exact: float
    alternative: str
    permutations: int


@dataclass(frozen=True)
class FactorialEffectResult:
    """Repeated-measures result for one main effect or interaction."""

    n_subjects: int
    df1_uncorrected: float
    df2_uncorrected: float
    gg_epsilon: float
    df1_gg: float
    df2_gg: float
    f_statistic: float
    p_uncorrected: float
    p_gg: float
    ss_effect: float
    ss_error_stratum: float


def exact_paired_sign_flip(
    differences: Iterable[float],
    *,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    max_pairs: int = 20,
) -> PairedContrastResult:
    """Test a paired mean contrast by enumerating all sign assignments.

    The null distribution is formed by multiplying each paired difference by
    ``-1`` or ``+1``. For ten matched seeds this evaluates all 1,024 possible
    assignments and has a minimum nonzero two-sided p-value of 2/1,024.

    ``max_pairs`` prevents accidental exponential work on large samples. Use a
    Monte Carlo randomization test instead when the number of pairs is larger.
    """

    values = np.asarray(list(differences), dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("differences must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(values)):
        raise ValueError("differences must contain only finite values")
    if values.size > max_pairs:
        raise ValueError(
            f"exact enumeration is limited to {max_pairs} pairs; received {values.size}"
        )
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    observed = float(values.mean())
    tolerance = 1e-12 * max(1.0, abs(observed))
    extreme = 0
    permutations = 1 << values.size

    for signs in product((-1.0, 1.0), repeat=values.size):
        statistic = float(np.dot(values, signs) / values.size)
        if alternative == "two-sided":
            is_extreme = abs(statistic) >= abs(observed) - tolerance
        elif alternative == "greater":
            is_extreme = statistic >= observed - tolerance
        else:
            is_extreme = statistic <= observed + tolerance
        extreme += int(is_extreme)

    return PairedContrastResult(
        n_pairs=int(values.size),
        mean_difference=observed,
        p_exact=float(extreme / permutations),
        alternative=alternative,
        permutations=permutations,
    )


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values in the original order.

    Finite values must lie in ``[0, 1]``. ``NaN`` values are retained and are
    excluded from the multiplicity family.
    """

    values = np.asarray(list(p_values), dtype=float)
    if values.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    if np.any(np.isinf(values)):
        raise ValueError("p_values may contain NaN but not infinity")

    finite_mask = np.isfinite(values)
    finite = values[finite_mask]
    if np.any((finite < 0.0) | (finite > 1.0)):
        raise ValueError("finite p-values must lie between zero and one")

    adjusted = np.full(values.shape, np.nan, dtype=float)
    if finite.size == 0:
        return adjusted

    order = np.argsort(finite, kind="mergesort")
    ranked = finite[order]
    scale = finite.size / np.arange(1, finite.size + 1, dtype=float)
    ranked_adjusted = np.minimum.accumulate((ranked * scale)[::-1])[::-1]
    ranked_adjusted = np.clip(ranked_adjusted, 0.0, 1.0)

    restored = np.empty_like(ranked_adjusted)
    restored[order] = ranked_adjusted
    adjusted[finite_mask] = restored
    return adjusted


def factorial_effect_projector(
    level_counts: Sequence[int], effect_axes: Sequence[int]
) -> np.ndarray:
    """Build the orthogonal projector for a balanced factorial effect.

    For a factor included in the effect, the projector uses its centered
    contrast space ``I - J/k``. Factors averaged out of the effect use ``J/k``.
    Kronecker products combine those spaces into main-effect or interaction
    projectors for the complete factorial grid.
    """

    counts = tuple(int(value) for value in level_counts)
    axes = tuple(int(value) for value in effect_axes)
    if not counts or any(value < 2 for value in counts):
        raise ValueError("every factor must contain at least two levels")
    if not axes or len(set(axes)) != len(axes):
        raise ValueError("effect_axes must contain unique factor indices")
    if min(axes) < 0 or max(axes) >= len(counts):
        raise ValueError("effect_axes contains an out-of-range factor index")

    matrices = []
    for axis, count in enumerate(counts):
        mean_space = np.ones((count, count), dtype=float) / count
        matrices.append(np.eye(count) - mean_space if axis in axes else mean_space)

    projector = matrices[0]
    for matrix in matrices[1:]:
        projector = np.kron(projector, matrix)
    return projector


def greenhouse_geisser_rm_test(
    values: Sequence[Sequence[float]] | np.ndarray,
    *,
    level_counts: Sequence[int],
    effect_axes: Sequence[int],
) -> FactorialEffectResult:
    """Test one within-subject factorial effect with GG-corrected degrees.

    ``values`` is an ``n_subjects × product(level_counts)`` matrix. The test
    partitions the balanced cell means with an orthogonal effect projector. Its
    error stratum is the subject-by-effect interaction. Greenhouse-Geisser
    epsilon is estimated from the covariance projected into that same contrast
    space and bounded to ``[1/r, 1]``, where ``r`` is the effect rank.

    This is the univariate repeated-measures approach used for the archived
    factorial summaries. It assumes a complete balanced grid and does not model
    missing cells, heteroskedastic between-subject groups, or random slopes.
    """

    matrix = np.asarray(values, dtype=float)
    counts = tuple(int(value) for value in level_counts)
    expected_cells = int(np.prod(counts))
    if matrix.ndim != 2 or matrix.shape[1] != expected_cells:
        raise ValueError(
            "values must have shape "
            f"(n_subjects, {expected_cells}) for level_counts={counts}"
        )
    if matrix.shape[0] < 2:
        raise ValueError("at least two repeated-measures subjects are required")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("values must form a complete finite panel")

    projector = factorial_effect_projector(counts, effect_axes)
    rank = int(round(float(np.trace(projector))))
    if rank < 1:
        raise ValueError("the requested effect has zero contrast rank")

    n_subjects = matrix.shape[0]
    cell_mean = matrix.mean(axis=0)
    residuals = matrix - cell_mean
    ss_effect = float(n_subjects * (cell_mean @ projector @ cell_mean))
    ss_error = float(sum(row @ projector @ row for row in residuals))

    df1 = float(rank)
    df2 = float(rank * (n_subjects - 1))
    if ss_error <= np.finfo(float).eps:
        f_statistic = float("inf") if ss_effect > np.finfo(float).eps else 0.0
    else:
        f_statistic = float((ss_effect / df1) / (ss_error / df2))

    covariance = np.cov(matrix, rowvar=False, ddof=1)
    projected_covariance = projector @ covariance @ projector
    trace = float(np.trace(projected_covariance))
    trace_square = float(np.trace(projected_covariance @ projected_covariance))
    if trace_square <= np.finfo(float).eps:
        epsilon = 1.0
    else:
        epsilon = float((trace * trace) / (rank * trace_square))
        epsilon = float(np.clip(epsilon, 1.0 / rank, 1.0))

    df1_gg = float(epsilon * df1)
    df2_gg = float(epsilon * df2)
    p_uncorrected = _f_survival(f_statistic, df1, df2)
    p_gg = _f_survival(f_statistic, df1_gg, df2_gg)

    return FactorialEffectResult(
        n_subjects=int(n_subjects),
        df1_uncorrected=df1,
        df2_uncorrected=df2,
        gg_epsilon=epsilon,
        df1_gg=df1_gg,
        df2_gg=df2_gg,
        f_statistic=f_statistic,
        p_uncorrected=p_uncorrected,
        p_gg=p_gg,
        ss_effect=ss_effect,
        ss_error_stratum=ss_error,
    )


def _f_survival(value: float, df1: float, df2: float) -> float:
    """Survival function of the F distribution without a SciPy dependency."""

    if value < 0.0 or df1 <= 0.0 or df2 <= 0.0:
        raise ValueError("F and its degrees of freedom must be nonnegative/positive")
    if value == float("inf"):
        return 0.0
    if value == 0.0:
        return 1.0
    z = df2 / (df2 + df1 * value)
    return float(_regularized_beta(z, df2 / 2.0, df1 / 2.0))


def _regularized_beta(x: float, a: float, b: float) -> float:
    if not (0.0 <= x <= 1.0) or a <= 0.0 or b <= 0.0:
        raise ValueError("invalid regularized-beta arguments")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    front = exp(
        lgamma(a + b)
        - lgamma(a)
        - lgamma(b)
        + a * log(x)
        + b * log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(
    a: float, b: float, x: float, *, max_iterations: int = 200, tolerance: float = 3e-14
) -> float:
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    result = d

    for iteration in range(1, max_iterations + 1):
        doubled = 2 * iteration
        coefficient = (
            iteration
            * (b - iteration)
            * x
            / ((qam + doubled) * (a + doubled))
        )
        d = 1.0 + coefficient * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + coefficient / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        result *= d * c

        coefficient = -(
            (a + iteration)
            * (qab + iteration)
            * x
            / ((a + doubled) * (qap + doubled))
        )
        d = 1.0 + coefficient * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + coefficient / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < tolerance:
            return result

    raise ArithmeticError("regularized-beta continued fraction did not converge")
