"""Cluster-level inference for image-quality and preference comparisons."""

from .metrics import (
    benjamini_hochberg,
    bootstrap_by_cluster,
    bootstrap_numeric_pair_by_cluster,
    bootstrap_pairwise_order_flip_by_cluster,
    bootstrap_tie_aware_pairwise_accuracy_by_cluster,
    paired_bootstrap_numeric_difference_by_cluster,
    paired_bootstrap_tie_aware_accuracy_difference_by_cluster,
    paired_cluster_bootstrap_difference,
    pairwise_order_flip_rate,
    pearson_r,
    spearman_rho,
    tie_aware_pairwise_accuracy,
)

__all__ = [
    "benjamini_hochberg",
    "bootstrap_by_cluster",
    "bootstrap_numeric_pair_by_cluster",
    "bootstrap_pairwise_order_flip_by_cluster",
    "bootstrap_tie_aware_pairwise_accuracy_by_cluster",
    "paired_bootstrap_numeric_difference_by_cluster",
    "paired_bootstrap_tie_aware_accuracy_difference_by_cluster",
    "paired_cluster_bootstrap_difference",
    "pairwise_order_flip_rate",
    "pearson_r",
    "spearman_rho",
    "tie_aware_pairwise_accuracy",
]
