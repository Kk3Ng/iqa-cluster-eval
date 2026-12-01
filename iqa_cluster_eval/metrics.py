from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


MetricFunction = Callable[[pd.DataFrame], float]


def benjamini_hochberg(p_values: Iterable[float]) -> list[float]:
    """Apply the Benjamini-Hochberg adjustment to finite p-values."""
    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if len(finite_indices) == 0:
        return adjusted.tolist()
    finite_values = values[finite_indices]
    if np.any((finite_values < 0) | (finite_values > 1)):
        raise ValueError("Finite p-values must be between zero and one.")
    order = np.argsort(finite_values, kind="stable")
    ordered = finite_values[order]
    ranks = np.arange(1, len(ordered) + 1, dtype=float)
    corrected = ordered * len(ordered) / ranks
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    corrected = np.clip(corrected, 0.0, 1.0)
    restored = np.empty_like(corrected)
    restored[order] = corrected
    adjusted[finite_indices] = restored
    return adjusted.tolist()


def cluster_bootstrap_sample(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    grouped_indices: list[np.ndarray],
    choices: np.ndarray,
) -> pd.DataFrame:
    selected = [grouped_indices[int(value)] for value in choices]
    sampled = frame.iloc[np.concatenate(selected)].reset_index(drop=True)
    # Give each draw a fresh group ID so repeated clusters retain their multiplicity.
    sampled[cluster_column] = np.concatenate(
        [np.full(len(indices), draw_index) for draw_index, indices in enumerate(selected)]
    )
    return sampled


def numeric_array(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Convert a column once before bootstrap sampling."""
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def finite_array_pairs(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(left) & np.isfinite(right)
    return left[mask], right[mask]


def pearson_arrays(left: np.ndarray, right: np.ndarray) -> float:
    left, right = finite_array_pairs(left, right)
    if len(left) < 3 or np.unique(left).size < 2 or np.unique(right).size < 2:
        return float("nan")
    return float(stats.pearsonr(left, right).statistic)


def spearman_arrays(left: np.ndarray, right: np.ndarray) -> float:
    left, right = finite_array_pairs(left, right)
    if len(left) < 3 or np.unique(left).size < 2 or np.unique(right).size < 2:
        return float("nan")
    return float(stats.spearmanr(left, right).statistic)


def median_absolute_difference_arrays(left: np.ndarray, right: np.ndarray) -> float:
    left, right = finite_array_pairs(left, right)
    if len(left) == 0:
        return float("nan")
    return float(np.median(np.abs(right - left)))


def pearson_r(frame: pd.DataFrame, score_column: str, target_column: str) -> float:
    return pearson_arrays(numeric_array(frame, score_column), numeric_array(frame, target_column))


def spearman_rho(frame: pd.DataFrame, score_column: str, target_column: str) -> float:
    return spearman_arrays(numeric_array(frame, score_column), numeric_array(frame, target_column))


def pairwise_accuracy_components(ranks: np.ndarray, scores: np.ndarray) -> tuple[float, int]:
    """Return total agreement credit and the number of comparable pairs in a cluster."""
    valid = np.isfinite(ranks) & np.isfinite(scores)
    ranks = ranks[valid]
    scores = scores[valid]
    if len(ranks) < 2:
        return 0.0, 0
    left, right = np.triu_indices(len(ranks), k=1)
    human_direction = np.sign(ranks[right] - ranks[left])
    comparable = human_direction != 0
    if not np.any(comparable):
        return 0.0, 0
    human_direction = human_direction[comparable]
    score_direction = np.sign(scores[left] - scores[right])[comparable]
    credits = np.where(score_direction == 0, 0.5, score_direction == human_direction)
    return float(np.sum(credits, dtype=float)), int(len(credits))


def pairwise_flip_components(original: np.ndarray, perturbed: np.ndarray) -> tuple[float, int]:
    """Return total reversal credit and the number of pairs in a cluster."""
    valid = np.isfinite(original) & np.isfinite(perturbed)
    original = original[valid]
    perturbed = perturbed[valid]
    if len(original) < 2:
        return 0.0, 0
    left, right = np.triu_indices(len(original), k=1)
    original_direction = np.sign(original[left] - original[right])
    perturbed_direction = np.sign(perturbed[left] - perturbed[right])
    both_tied = (original_direction == 0) & (perturbed_direction == 0)
    one_tied = (original_direction == 0) ^ (perturbed_direction == 0)
    reversed_order = (
        (original_direction != 0)
        & (perturbed_direction != 0)
        & (original_direction != perturbed_direction)
    )
    credits = np.zeros(len(left), dtype=float)
    credits[one_tied] = 0.5
    credits[reversed_order] = 1.0
    credits[both_tied] = 0.0
    return float(np.sum(credits, dtype=float)), int(len(credits))


def tie_aware_pairwise_accuracy(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    rank_column: str = "rank",
    score_column: str = "score",
) -> tuple[float, int]:
    credit_sum = 0.0
    pair_count = 0
    for _, group in cluster_groups(frame, cluster_column):
        credits, pairs = pairwise_accuracy_components(
            numeric_array(group, rank_column),
            numeric_array(group, score_column),
        )
        credit_sum += credits
        pair_count += pairs
    return (credit_sum / pair_count if pair_count else float("nan"), pair_count)


def pairwise_order_flip_rate(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    original_column: str = "score_original",
    perturbed_column: str = "score_perturbed",
) -> tuple[float, int]:
    credit_sum = 0.0
    pair_count = 0
    for _, group in cluster_groups(frame, cluster_column):
        credits, pairs = pairwise_flip_components(
            numeric_array(group, original_column),
            numeric_array(group, perturbed_column),
        )
        credit_sum += credits
        pair_count += pairs
    return (credit_sum / pair_count if pair_count else float("nan"), pair_count)


def cluster_groups(frame: pd.DataFrame, cluster_column: str):
    if frame[cluster_column].isna().any():
        raise ValueError("Each row needs a cluster ID.")
    return frame.groupby(cluster_column, sort=False, observed=True)


def grouped_row_indices(frame: pd.DataFrame, cluster_column: str) -> list[np.ndarray]:
    return list(cluster_groups(frame, cluster_column).indices.values())


def matched_rows(frame: pd.DataFrame, cluster_column: str, *columns: str) -> pd.DataFrame:
    if frame[cluster_column].isna().any():
        raise ValueError("Each row needs a cluster ID.")
    mask = np.logical_and.reduce([np.isfinite(numeric_array(frame, col)) for col in columns])
    return frame.loc[mask].reset_index(drop=True)


def interval_from_estimates(
    *,
    point: float,
    estimates: np.ndarray | list[float],
    repetitions: int,
    clusters: int,
    confidence_level: float,
) -> dict[str, Any]:
    finite = np.asarray(estimates, dtype=float)
    finite = finite[np.isfinite(finite)]
    alpha = 1.0 - confidence_level
    if len(finite) == 0:
        ci_low = ci_high = float("nan")
    else:
        ci_low, ci_high = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
    return {
        "point": float(point),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "valid_repetitions": int(len(finite)),
        "repetitions": repetitions,
        "clusters": clusters,
    }


def numeric_statistic(name: str) -> Callable[[np.ndarray, np.ndarray], float]:
    statistics = {
        "pearson_r": pearson_arrays,
        "spearman_rho": spearman_arrays,
        "median_absolute_difference": median_absolute_difference_arrays,
    }
    try:
        return statistics[name]
    except KeyError as exc:
        raise ValueError(f"Unknown numeric statistic: {name}") from exc


def bootstrap_numeric_pair_by_cluster(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    left_column: str,
    right_column: str,
    statistic: str,
    repetitions: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Resample clusters to estimate uncertainty for a two-column statistic."""
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between zero and one.")
    if frame.empty:
        return interval_from_estimates(
            point=float("nan"),
            estimates=[],
            repetitions=repetitions,
            clusters=0,
            confidence_level=confidence_level,
        )
    working = frame.reset_index(drop=True)
    left = numeric_array(working, left_column)
    right = numeric_array(working, right_column)
    metric = numeric_statistic(statistic)
    groups = grouped_row_indices(working, cluster_column)
    point = metric(left, right)
    if not groups:
        return interval_from_estimates(
            point=point,
            estimates=[],
            repetitions=repetitions,
            clusters=0,
            confidence_level=confidence_level,
        )
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)
    cluster_count = len(groups)
    for index in range(repetitions):
        choices = rng.integers(0, cluster_count, size=cluster_count)
        selected = np.concatenate([groups[int(value)] for value in choices])
        estimates[index] = metric(left[selected], right[selected])
    return interval_from_estimates(
        point=point,
        estimates=estimates,
        repetitions=repetitions,
        clusters=cluster_count,
        confidence_level=confidence_level,
    )


def cluster_pairwise_components(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    left_column: str,
    right_column: str,
    component_function: Callable[[np.ndarray, np.ndarray], tuple[float, int]],
) -> tuple[np.ndarray, np.ndarray]:
    working = frame.reset_index(drop=True)
    left = numeric_array(working, left_column)
    right = numeric_array(working, right_column)
    groups = grouped_row_indices(working, cluster_column)
    numerators = np.empty(len(groups), dtype=float)
    denominators = np.empty(len(groups), dtype=np.int64)
    for index, indices in enumerate(groups):
        numerators[index], denominators[index] = component_function(
            left[indices], right[indices]
        )
    return numerators, denominators


def bootstrap_ratio_components(
    numerators: np.ndarray,
    denominators: np.ndarray,
    *,
    repetitions: int,
    seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    denominator = int(np.sum(denominators))
    point = float(np.sum(numerators) / denominator) if denominator else float("nan")
    cluster_count = len(numerators)
    if cluster_count == 0:
        return interval_from_estimates(
            point=point,
            estimates=[],
            repetitions=repetitions,
            clusters=0,
            confidence_level=confidence_level,
        )
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        choices = rng.integers(0, cluster_count, size=cluster_count)
        sampled_denominator = int(np.sum(denominators[choices]))
        estimates[index] = (
            float(np.sum(numerators[choices]) / sampled_denominator)
            if sampled_denominator
            else float("nan")
        )
    return interval_from_estimates(
        point=point,
        estimates=estimates,
        repetitions=repetitions,
        clusters=cluster_count,
        confidence_level=confidence_level,
    )


def bootstrap_tie_aware_pairwise_accuracy_by_cluster(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    score_column: str = "score",
    rank_column: str = "rank",
    repetitions: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between zero and one.")
    numerators, denominators = cluster_pairwise_components(
        frame,
        cluster_column=cluster_column,
        left_column=rank_column,
        right_column=score_column,
        component_function=pairwise_accuracy_components,
    )
    return bootstrap_ratio_components(
        numerators,
        denominators,
        repetitions=repetitions,
        seed=seed,
        confidence_level=confidence_level,
    )


def bootstrap_pairwise_order_flip_by_cluster(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    original_column: str = "score_original",
    perturbed_column: str = "score_perturbed",
    repetitions: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between zero and one.")
    numerators, denominators = cluster_pairwise_components(
        frame,
        cluster_column=cluster_column,
        left_column=original_column,
        right_column=perturbed_column,
        component_function=pairwise_flip_components,
    )
    return bootstrap_ratio_components(
        numerators,
        denominators,
        repetitions=repetitions,
        seed=seed,
        confidence_level=confidence_level,
    )


def paired_bootstrap_numeric_difference_by_cluster(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    left_score_column: str,
    right_score_column: str,
    target_column: str,
    statistic: str,
    repetitions: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between zero and one.")
    frame = matched_rows(frame, cluster_column, left_score_column, right_score_column, target_column)
    if frame.empty:
        return {
            **interval_from_estimates(
                point=float("nan"),
                estimates=[],
                repetitions=repetitions,
                clusters=0,
                confidence_level=confidence_level,
            ),
            "two_sided_sign_probability": float("nan"),
        }
    working = frame.reset_index(drop=True)
    left = numeric_array(working, left_score_column)
    right = numeric_array(working, right_score_column)
    target = numeric_array(working, target_column)
    metric = numeric_statistic(statistic)
    groups = grouped_row_indices(working, cluster_column)
    point = metric(left, target) - metric(right, target)
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(repetitions):
        choices = rng.integers(0, len(groups), size=len(groups))
        selected = np.concatenate([groups[int(value)] for value in choices])
        value = metric(left[selected], target[selected]) - metric(right[selected], target[selected])
        if math.isfinite(value):
            estimates.append(float(value))
    interval = interval_from_estimates(
        point=point,
        estimates=estimates,
        repetitions=repetitions,
        clusters=len(groups),
        confidence_level=confidence_level,
    )
    if estimates:
        array = np.asarray(estimates)
        sign_probability = float(
            min(1.0, 2 * min(np.mean(array <= 0), np.mean(array >= 0)))
        )
    else:
        sign_probability = float("nan")
    return {**interval, "two_sided_sign_probability": sign_probability}


def paired_bootstrap_tie_aware_accuracy_difference_by_cluster(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    left_score_column: str,
    right_score_column: str,
    rank_column: str = "rank",
    repetitions: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between zero and one.")
    frame = matched_rows(frame, cluster_column, left_score_column, right_score_column, rank_column)
    left_num, left_den = cluster_pairwise_components(
        frame,
        cluster_column=cluster_column,
        left_column=rank_column,
        right_column=left_score_column,
        component_function=pairwise_accuracy_components,
    )
    right_num, right_den = cluster_pairwise_components(
        frame,
        cluster_column=cluster_column,
        left_column=rank_column,
        right_column=right_score_column,
        component_function=pairwise_accuracy_components,
    )
    left_total = int(np.sum(left_den))
    right_total = int(np.sum(right_den))
    left_point = float(np.sum(left_num) / left_total) if left_total else float("nan")
    right_point = float(np.sum(right_num) / right_total) if right_total else float("nan")
    point = left_point - right_point
    cluster_count = len(left_num)
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(repetitions):
        choices = rng.integers(0, cluster_count, size=cluster_count)
        left_count = int(np.sum(left_den[choices]))
        right_count = int(np.sum(right_den[choices]))
        if not left_count or not right_count:
            continue
        value = float(
            np.sum(left_num[choices]) / left_count
            - np.sum(right_num[choices]) / right_count
        )
        if math.isfinite(value):
            estimates.append(value)
    interval = interval_from_estimates(
        point=point,
        estimates=estimates,
        repetitions=repetitions,
        clusters=cluster_count,
        confidence_level=confidence_level,
    )
    if estimates:
        array = np.asarray(estimates)
        sign_probability = float(
            min(1.0, 2 * min(np.mean(array <= 0), np.mean(array >= 0)))
        )
    else:
        sign_probability = float("nan")
    return {**interval, "two_sided_sign_probability": sign_probability}


def bootstrap_by_cluster(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    metric: MetricFunction,
    repetitions: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between zero and one.")
    if frame.empty:
        return {
            "point": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "valid_repetitions": 0,
            "repetitions": repetitions,
            "clusters": 0,
        }

    working = frame.reset_index(drop=True)
    grouped_indices = grouped_row_indices(working, cluster_column)
    point = float(metric(working))
    if not grouped_indices:
        return {
            "point": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "valid_repetitions": 0,
            "repetitions": repetitions,
            "clusters": 0,
        }

    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)
    cluster_count = len(grouped_indices)
    for index in range(repetitions):
        choices = rng.integers(0, cluster_count, size=cluster_count)
        sampled = cluster_bootstrap_sample(
            working,
            cluster_column=cluster_column,
            grouped_indices=grouped_indices,
            choices=choices,
        )
        estimates[index] = metric(sampled)
    estimates = estimates[np.isfinite(estimates)]
    alpha = 1.0 - confidence_level
    if len(estimates) == 0:
        ci_low = ci_high = float("nan")
    else:
        ci_low, ci_high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return {
        "point": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "valid_repetitions": int(len(estimates)),
        "repetitions": repetitions,
        "clusters": cluster_count,
    }


def paired_cluster_bootstrap_difference(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    metric_left: MetricFunction,
    metric_right: MetricFunction,
    repetitions: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between zero and one.")
    if frame.empty:
        return {
            "point": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "valid_repetitions": 0,
            "repetitions": repetitions,
            "clusters": 0,
            "two_sided_sign_probability": float("nan"),
        }
    working = frame.reset_index(drop=True)
    grouped_indices = grouped_row_indices(working, cluster_column)

    def difference(sample: pd.DataFrame) -> float:
        return float(metric_left(sample) - metric_right(sample))

    point = difference(working)
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(repetitions):
        choices = rng.integers(0, len(grouped_indices), size=len(grouped_indices))
        sampled = cluster_bootstrap_sample(
            working,
            cluster_column=cluster_column,
            grouped_indices=grouped_indices,
            choices=choices,
        )
        value = difference(sampled)
        if math.isfinite(value):
            estimates.append(value)
    alpha = 1.0 - confidence_level
    if estimates:
        array = np.asarray(estimates)
        ci_low, ci_high = np.quantile(array, [alpha / 2, 1 - alpha / 2])
        sign_probability = float(
            min(1.0, 2 * min(np.mean(array <= 0), np.mean(array >= 0)))
        )
    else:
        ci_low = ci_high = sign_probability = float("nan")
    return {
        "point": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "valid_repetitions": len(estimates),
        "repetitions": repetitions,
        "clusters": len(grouped_indices),
        "two_sided_sign_probability": sign_probability,
    }
