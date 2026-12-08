"""Grades several picks CSVs in one go, loading the predictions and the answer key only once.

Usage:
    python grade_many.py <mAP_rectangles.pkl> <gt.pkl> --split tune|report <picks.csv> [<picks.csv> ...]

For each file, this prints the same table as joint_grader.py, using joint_grader.py's own functions, so the
numbers are identical to running joint_grader.py on each file separately. At the end, it prints one compact
table with the joint miss rate and the type-macro Soft mAP at 3 / 5 / 8 s for every file.
"""
import argparse
from pathlib import Path

from joint_grader import (CHECKPOINTS, TRAJECTORY_BUCKETS, TYPE_NAMES, average_precision, read_picks,
                          score_picks, soft_average_precision, summarize)


def macro_metrics(misses, map_groups):
    """{checkpoint: (miss rate, type-macro mAP, type-macro Soft mAP)}, computed exactly like summarize()."""
    out = {}
    for checkpoint in CHECKPOINTS:
        miss_count, pair_count = misses[checkpoint]
        hard_types, soft_types = [], []
        for object_type in TYPE_NAMES.values():
            hard, soft = [], []
            for trajectory_type in TRAJECTORY_BUCKETS:
                hard_samples, soft_samples, positives = map_groups[(object_type, trajectory_type, checkpoint)]
                if positives:
                    hard.append(average_precision(hard_samples, positives))
                    soft.append(soft_average_precision(soft_samples, positives))
            if hard:
                hard_types.append(sum(hard) / len(hard))
                soft_types.append(sum(soft) / len(soft))
        out[checkpoint] = (miss_count / pair_count if pair_count else float('nan'),
                           sum(hard_types) / len(hard_types) if hard_types else float('nan'),
                           sum(soft_types) / len(soft_types) if soft_types else float('nan'))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('predictions', type=Path)
    ap.add_argument('ground_truth', type=Path)
    ap.add_argument('--split', choices=('tune', 'report'), required=True)
    ap.add_argument('picks', type=Path, nargs='+')
    args = ap.parse_args()
    from interaction_tests import hits, load_agents, load_pred
    from utils import load_data

    predictions = load_data(args.predictions)
    ground_truth = load_data(args.ground_truth)
    results = {}
    for path in args.picks:
        picks = read_picks(path, args.split, 'score')
        if not picks:
            raise SystemExit(f'No picks found for the {args.split} split in {path}')
        misses, map_groups, scored_pairs = score_picks(
            picks, predictions, ground_truth, args.split, load_agents, load_pred, hits)
        print(f'\n=== {path.name}  (split: {args.split}, ranking column: score)')
        summarize(misses, map_groups, scored_pairs)
        results[path.name] = macro_metrics(misses, map_groups)

    names = list(CHECKPOINTS)
    width = max(len(n) for n in results) + 2
    print(f'\nSummary, {args.split} half (miss rate: lower is better; Soft mAP: higher is better)')
    print(f'{"file":<{width}}' + ''.join(f'{"miss " + c:>11}' for c in names)
          + ''.join(f'{"SoftmAP " + c:>13}' for c in names))
    for name, m in results.items():
        print(f'{name:<{width}}' + ''.join(f'{m[c][0]:>11.3f}' for c in names)
              + ''.join(f'{m[c][2]:>13.3f}' for c in names))


if __name__ == '__main__':
    main()
