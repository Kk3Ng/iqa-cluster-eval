from __future__ import annotations

import unittest

import numpy as np
import pandas as pd


from iqa_cluster_eval.metrics import (
    benjamini_hochberg,
    bootstrap_by_cluster,
    bootstrap_numeric_pair_by_cluster,
    bootstrap_pairwise_order_flip_by_cluster,
    bootstrap_tie_aware_pairwise_accuracy_by_cluster,
    cluster_bootstrap_sample,
    paired_bootstrap_numeric_difference_by_cluster,
    paired_bootstrap_tie_aware_accuracy_difference_by_cluster,
    paired_cluster_bootstrap_difference,
    pairwise_order_flip_rate,
    pearson_r,
    spearman_rho,
    tie_aware_pairwise_accuracy,
)


class AnalysisUtilsTests(unittest.TestCase):
    def test_benjamini_hochberg_is_monotone_and_preserves_missing_values(self) -> None:
        adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.20, float("nan")])
        self.assertAlmostEqual(adjusted[0], 0.04)
        self.assertAlmostEqual(adjusted[1], 0.05333333333333334)
        self.assertAlmostEqual(adjusted[2], 0.05333333333333334)
        self.assertAlmostEqual(adjusted[3], 0.20)
        self.assertTrue(np.isnan(adjusted[4]))

    def test_correlations_and_cluster_bootstrap_are_exact_for_linear_data(self) -> None:
        frame = pd.DataFrame(
            {
                "cluster": ["a", "a", "b", "b", "c", "c"],
                "score": [1, 2, 3, 4, 5, 6],
                "target": [2, 4, 6, 8, 10, 12],
            }
        )
        self.assertAlmostEqual(pearson_r(frame, "score", "target"), 1.0)
        self.assertAlmostEqual(spearman_rho(frame, "score", "target"), 1.0)
        interval = bootstrap_by_cluster(
            frame,
            cluster_column="cluster",
            metric=lambda sample: pearson_r(sample, "score", "target"),
            repetitions=200,
            seed=17,
        )
        self.assertAlmostEqual(interval["point"], 1.0)
        self.assertAlmostEqual(interval["ci_low"], 1.0)
        self.assertAlmostEqual(interval["ci_high"], 1.0)

    def test_pairwise_accuracy_uses_half_credit_for_predicted_ties(self) -> None:
        frame = pd.DataFrame(
            {
                "prompt_cluster": ["a", "a", "a", "b", "b"],
                "rank": [1, 2, 3, 1, 2],
                "score": [3.0, 2.0, 1.0, 0.5, 0.5],
            }
        )
        accuracy, pairs = tie_aware_pairwise_accuracy(
            frame,
            cluster_column="prompt_cluster",
        )
        self.assertEqual(pairs, 4)
        self.assertAlmostEqual(accuracy, 0.875)

    def test_pairwise_flip_rate_handles_reversals_and_ties(self) -> None:
        frame = pd.DataFrame(
            {
                "prompt_cluster": ["a", "a", "a", "b", "b"],
                "score_original": [3.0, 2.0, 1.0, 1.0, 1.0],
                "score_perturbed": [1.0, 2.0, 3.0, 2.0, 1.0],
            }
        )
        rate, pairs = pairwise_order_flip_rate(frame, cluster_column="prompt_cluster")
        self.assertEqual(pairs, 4)
        self.assertAlmostEqual(rate, 0.875)

    def test_bootstrap_is_deterministic(self) -> None:
        frame = pd.DataFrame(
            {
                "cluster": ["a", "a", "b", "b", "c", "c"],
                "score": [1, 4, 2, 8, 3, 5],
                "target": [1, 3, 2, 7, 6, 4],
            }
        )
        arguments = {
            "cluster_column": "cluster",
            "metric": lambda sample: spearman_rho(sample, "score", "target"),
            "repetitions": 100,
            "seed": 23,
        }
        self.assertEqual(bootstrap_by_cluster(frame, **arguments), bootstrap_by_cluster(frame, **arguments))

    def test_fast_numeric_bootstrap_matches_dataframe_reference(self) -> None:
        frame = pd.DataFrame(
            {
                "cluster": ["a", "a", "a", "b", "b", "c", "c", "c"],
                "score": [1.0, 4.0, 2.0, 8.0, 3.0, 5.0, 7.0, 6.0],
                "target": [1.5, 3.0, 2.5, 7.0, 2.0, 4.0, 8.0, 5.0],
            }
        )
        for statistic, metric in (
            ("pearson_r", lambda sample: pearson_r(sample, "score", "target")),
            ("spearman_rho", lambda sample: spearman_rho(sample, "score", "target")),
            (
                "median_absolute_difference",
                lambda sample: float(np.median(np.abs(sample["target"] - sample["score"]))),
            ),
        ):
            reference = bootstrap_by_cluster(
                frame,
                cluster_column="cluster",
                metric=metric,
                repetitions=80,
                seed=29,
            )
            fast = bootstrap_numeric_pair_by_cluster(
                frame,
                cluster_column="cluster",
                left_column="score",
                right_column="target",
                statistic=statistic,
                repetitions=80,
                seed=29,
            )
            self.assertEqual(reference, fast)

    def test_fast_pairwise_bootstraps_match_dataframe_reference(self) -> None:
        frame = pd.DataFrame(
            {
                "cluster": ["a", "a", "a", "b", "b", "c", "c"],
                "rank": [1, 2, 3, 1, 2, 1, 2],
                "score": [3.0, 2.0, 1.0, 0.5, 0.5, 2.0, 1.0],
                "score_original": [3.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0],
                "score_perturbed": [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 1.0],
            }
        )
        accuracy_reference = bootstrap_by_cluster(
            frame,
            cluster_column="cluster",
            metric=lambda sample: tie_aware_pairwise_accuracy(
                sample,
                cluster_column="cluster",
            )[0],
            repetitions=80,
            seed=31,
        )
        accuracy_fast = bootstrap_tie_aware_pairwise_accuracy_by_cluster(
            frame,
            cluster_column="cluster",
            score_column="score",
            repetitions=80,
            seed=31,
        )
        self.assertEqual(accuracy_reference, accuracy_fast)

        flip_reference = bootstrap_by_cluster(
            frame,
            cluster_column="cluster",
            metric=lambda sample: pairwise_order_flip_rate(
                sample,
                cluster_column="cluster",
            )[0],
            repetitions=80,
            seed=37,
        )
        flip_fast = bootstrap_pairwise_order_flip_by_cluster(
            frame,
            cluster_column="cluster",
            repetitions=80,
            seed=37,
        )
        self.assertEqual(flip_reference, flip_fast)

    def test_fast_paired_bootstraps_match_dataframe_reference(self) -> None:
        frame = pd.DataFrame(
            {
                "cluster": ["a", "a", "a", "b", "b", "c", "c", "c"],
                "rank": [1, 2, 3, 1, 2, 1, 2, 3],
                "score_left": [3.0, 2.0, 1.0, 1.5, 0.5, 4.0, 2.0, 1.0],
                "score_right": [1.0, 2.0, 3.0, 0.5, 1.5, 1.0, 2.0, 4.0],
                "target": [2.5, 2.0, 1.0, 1.5, 0.2, 3.0, 2.2, 0.8],
            }
        )
        numeric_reference = paired_cluster_bootstrap_difference(
            frame,
            cluster_column="cluster",
            metric_left=lambda sample: spearman_rho(sample, "score_left", "target"),
            metric_right=lambda sample: spearman_rho(sample, "score_right", "target"),
            repetitions=80,
            seed=41,
        )
        numeric_fast = paired_bootstrap_numeric_difference_by_cluster(
            frame,
            cluster_column="cluster",
            left_score_column="score_left",
            right_score_column="score_right",
            target_column="target",
            statistic="spearman_rho",
            repetitions=80,
            seed=41,
        )
        self.assertEqual(numeric_reference, numeric_fast)

        ranking_reference = paired_cluster_bootstrap_difference(
            frame,
            cluster_column="cluster",
            metric_left=lambda sample: tie_aware_pairwise_accuracy(
                sample,
                cluster_column="cluster",
                score_column="score_left",
            )[0],
            metric_right=lambda sample: tie_aware_pairwise_accuracy(
                sample,
                cluster_column="cluster",
                score_column="score_right",
            )[0],
            repetitions=80,
            seed=43,
        )
        ranking_fast = paired_bootstrap_tie_aware_accuracy_difference_by_cluster(
            frame,
            cluster_column="cluster",
            left_score_column="score_left",
            right_score_column="score_right",
            repetitions=80,
            seed=43,
        )
        self.assertEqual(ranking_reference, ranking_fast)

    def test_repeated_cluster_draws_remain_independent_clusters(self) -> None:
        frame = pd.DataFrame(
            {
                "cluster": ["a", "a", "a", "b", "b", "c"],
                "value": [1, 2, 3, 4, 5, 6],
            }
        )
        grouped = [
            indices.to_numpy()
            for _, indices in frame.groupby("cluster", sort=False).groups.items()
        ]
        sampled = cluster_bootstrap_sample(
            frame,
            cluster_column="cluster",
            grouped_indices=grouped,
            choices=np.asarray([0, 0, 1]),
        )
        self.assertEqual(sampled.groupby("cluster").size().tolist(), [3, 3, 2])
        self.assertEqual(sampled["cluster"].nunique(), 3)


if __name__ == "__main__":
    unittest.main()
