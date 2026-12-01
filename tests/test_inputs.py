import unittest

import numpy as np
import pandas as pd

from iqa_cluster_eval import (
    bootstrap_by_cluster,
    paired_bootstrap_numeric_difference_by_cluster,
    paired_bootstrap_tie_aware_accuracy_difference_by_cluster,
    spearman_rho,
)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "group": ["a", "a", "a", "b", "b", "b", "c"],
            "rank": [1, 2, 3, 1, 2, 3, 2],
            "left": [3, 2, 1, np.nan, 2, 1, np.inf],
            "right": [1, "missing", 3, 3, 2, 1, 0],
        })
        self.opts = dict(cluster_column="group", left_score_column="left",
                         right_score_column="right", repetitions=60, seed=48)

    def test_paired_comparisons_use_the_same_complete_rows(self):
        common = self.frame.iloc[[0, 2, 4, 5]]
        for function, options in (
            (paired_bootstrap_numeric_difference_by_cluster,
             {"target_column": "rank", "statistic": "spearman_rho"}),
            (paired_bootstrap_tie_aware_accuracy_difference_by_cluster,
             {"rank_column": "rank"}),
        ):
            with self.subTest(metric=function.__name__):
                result = function(self.frame, **self.opts, **options)
                self.assertEqual(result, function(common, **self.opts, **options))
                self.assertEqual(result["clusters"], 2)

    def test_missing_cluster_id_is_rejected(self):
        self.frame.loc[1, "group"] = None
        with self.assertRaisesRegex(ValueError, "cluster ID"):
            paired_bootstrap_tie_aware_accuracy_difference_by_cluster(self.frame, **self.opts)
        with self.assertRaisesRegex(ValueError, "cluster ID"):
            bootstrap_by_cluster(self.frame, cluster_column="group", metric=len, seed=2, repetitions=3)

    def test_nonconsecutive_index_and_unused_categories(self):
        common = self.frame.iloc[[0, 2, 4, 5]].copy()
        common["group"] = pd.Categorical(common["group"], categories=["a", "b", "unused"])
        result = paired_bootstrap_tie_aware_accuracy_difference_by_cluster(common, **self.opts)
        self.assertEqual(result["clusters"], 2)
        self.assertAlmostEqual(result["point"], 0.5)

    def test_all_human_ties_are_undefined(self):
        self.frame["rank"] = 1
        result = paired_bootstrap_tie_aware_accuracy_difference_by_cluster(self.frame, **self.opts)
        self.assertTrue(np.isnan(result["point"]))
        self.assertTrue(np.isnan(result["ci_low"]))
        self.assertEqual(result["valid_repetitions"], 0)

    def test_nullable_numeric_columns(self):
        frame = pd.DataFrame({"a": pd.array([4, None, 2, 1], dtype="Int64"), "b": [8, 4, 4, 2]})
        self.assertAlmostEqual(spearman_rho(frame, "a", "b"), 1.0)
