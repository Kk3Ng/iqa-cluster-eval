"""Compare the within-cluster preference accuracy of two evaluators in a CSV."""

import argparse
import math

import numpy as np
import pandas as pd

from .metrics import (
    numeric_array,
    paired_bootstrap_tie_aware_accuracy_difference_by_cluster,
    tie_aware_pairwise_accuracy,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="One row per image or candidate.")
    parser.add_argument("--cluster", default="prompt")
    parser.add_argument("--rank", default="rank", help="Lower human rank is better.")
    parser.add_argument("--left", default="score_a", help="Higher evaluator score is better.")
    parser.add_argument("--right", default="score_b", help="Higher evaluator score is better.")
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    try:
        frame = pd.read_csv(args.csv, dtype={args.cluster: str}, keep_default_na=False)
        columns = [args.cluster, args.rank, args.left, args.right]
        if missing := set(columns).difference(frame.columns):
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        if frame[args.cluster].str.strip().eq("").any():
            raise ValueError("Each row needs a cluster ID.")
        matched = np.logical_and.reduce([
            np.isfinite(numeric_array(frame, name)) for name in columns[1:]
        ])
        common = frame.loc[matched]
        interval = paired_bootstrap_tie_aware_accuracy_difference_by_cluster(
            common, cluster_column=args.cluster, rank_column=args.rank,
            left_score_column=args.left, right_score_column=args.right,
            repetitions=args.repetitions, seed=args.seed,
        )
        left, count = tie_aware_pairwise_accuracy(
            common, cluster_column=args.cluster, rank_column=args.rank, score_column=args.left
        )
        right, _ = tie_aware_pairwise_accuracy(
            common, cluster_column=args.cluster, rank_column=args.rank, score_column=args.right
        )
        if not math.isfinite(interval["point"]):
            raise ValueError("No comparable within-cluster pairs on the matched rows.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Matched rows: {len(common)}/{len(frame)} | Clusters: {interval['clusters']} | Comparable pairs: {count}")
    print(f"Preference accuracy: {args.left} = {left:.3f}, {args.right} = {right:.3f}")
    print(f"Difference (left - right): {interval['point']:+.3f} "
          f"| 95% cluster percentile interval: [{interval['ci_low']:+.3f}, {interval['ci_high']:+.3f}]")
    print(f"Valid bootstrap draws: {interval['valid_repetitions']}/{interval['repetitions']} | Seed: {args.seed}")


if __name__ == "__main__":
    main()
