# IQA Cluster Eval

How much better does one image-quality evaluator agree with human preferences when several images share the same prompt? This Python package estimates the difference and its uncertainty. It keeps images from each prompt together during resampling and gives both evaluators the same draws. A source image ID can play the same role when several distortions come from one reference image.

## Try the comparison

From a clone of this repository with Python 3.10 or later:

```sh
python -m pip install .
python -m iqa_cluster_eval examples/preferences.csv
```

The example uses 24 hand-constructed rows across eight fictional prompts. It runs on CPU and needs no image files, model weights or external service.

```text
Matched rows: 24/24 | Clusters: 8 | Comparable pairs: 23
Preference accuracy: score_a = 0.891, score_b = 0.587
Difference (left - right): +0.304 | 95% cluster percentile interval: [-0.021, +0.619]
Valid bootstrap draws: 2000/2000 | Seed: 17
```

Evaluator A agrees with the ranking more often on these pairs. The interval spans zero. With eight prompts, this example illustrates why the observed difference alone gives an incomplete picture.

## Use your own scores

Supply one row per candidate, one cluster ID, a human preference rank (lower is better) and two evaluator scores (higher is better). Rank candidates within each cluster. For a distance metric, negate its values first if lower means better. To use different column names:

```sh
python -m iqa_cluster_eval scores.csv --cluster source_id --rank human_rank --left proposed --right baseline --repetitions 5000 --seed 17
```

The command reports how many rows have a finite rank and scores from both evaluators. Each pair within a cluster gets equal weight across the dataset, so a larger cluster can contribute more pairs. A human tie excludes the pair. An evaluator tie receives half credit. The reported difference is A’s accuracy minus B’s on the matched pairs.

## What the interval measures

Each bootstrap replicate draws as many clusters as were observed, with replacement, and carries every retained row of a drawn cluster along with it. A cluster drawn twice contributes twice. The two evaluators see the same draw. The central 95% of finite bootstrap differences supplies the percentile interval. A draw containing only tied human ranks can yield an undefined difference, so the output includes the count of valid draws.

Choose the cluster ID to match the independent sampling unit of your study. The interval reflects variation across those units. Rater uncertainty and crossed dependencies, such as the same rater scoring many prompts, need an analysis designed for that sampling scheme.

## Python API

For continuous human quality scores (for example, mean opinion scores), compare the two pooled correlations on jointly observed images. This example expects your CSV to contain a `mos` column with higher scores for better quality.

```python
import pandas as pd
from iqa_cluster_eval import paired_bootstrap_numeric_difference_by_cluster

images = pd.read_csv("scores_with_mos.csv")
result = paired_bootstrap_numeric_difference_by_cluster(
    images,
    cluster_column="source_id",
    left_score_column="proposed",
    right_score_column="baseline",
    target_column="mos",
    statistic="spearman_rho",
    repetitions=2000,
    seed=17,
)
print(result["point"], result["ci_low"], result["ci_high"])
```

| Question | Function |
| --- | --- |
| How well do scores correlate with human judgments? | `bootstrap_numeric_pair_by_cluster` with `pearson_r` or `spearman_rho` |
| Do two evaluators differ in within-prompt ranking accuracy? | `paired_bootstrap_tie_aware_accuracy_difference_by_cluster` |
| How often does a perturbation reverse a pair’s ranking? | `bootstrap_pairwise_order_flip_by_cluster` |
| How does a custom statistic vary across clusters? | `bootstrap_by_cluster` or `paired_cluster_bootstrap_difference` with your metric callbacks |

Correlations require at least three finite rows and variation in both variables. For order flips, a reversal counts as one, a tie in exactly one condition counts as half, and a tie in both counts as zero. Paired results also expose `two_sided_sign_probability`, a descriptive measure computed as twice the smaller fraction of finite bootstrap differences on either side of zero, capped at one. Formal hypothesis tests require a specified null model.

## Check the implementation

```sh
python -m unittest discover -s tests -v
```

The tests compare optimized implementations with a DataFrame reference under identical bootstrap draws. They also cover duplicate draws, ties, missing evaluator scores, invalid cluster IDs and unused categories.

MIT licensed. See [LICENSE](LICENSE).
