"""Split TraDiE sample/GT pickles into chunks and merge per-chunk prediction pickles.

apply_policies.py handles about one scene per second, so the full Waymo val split is
processed as a Slurm array (see slurm/policies_array.sh), one chunk per task.

  python slurm/tradie_chunks.py split <samples.pkl> <gt.pkl> <work_dir> <index> <count>
  python slurm/tradie_chunks.py merge <work_dir>

Layout of <work_dir>: chunks/ (split output), preds/ (apply_policies.py output per chunk),
merged/ (one prediction pickle per policy plus gt.pkl covering the same scenes).
"""
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path


def split(samples_path, gt_path, work_dir, index, count):
    with open(samples_path, 'rb') as f:
        samples = pickle.load(f)
    with open(gt_path, 'rb') as f:
        gt = pickle.load(f)

    # apply_policies.py requires identical scenario sets; scenes without evaluated
    # agents are skipped by the sampler, so keep only the shared ones.
    shared = sorted(set(samples) & set(gt))
    if index == 0:
        print(f'samples={len(samples)} gt={len(gt)} shared={len(shared)}')
    keys = shared[index::count]

    out_dir = Path(work_dir) / 'chunks'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f'chunk{index:03d}.pkl', 'wb') as f:
        pickle.dump({k: samples[k] for k in keys}, f)
    with open(out_dir / f'gt{index:03d}.pkl', 'wb') as f:
        pickle.dump({k: gt[k] for k in keys}, f)
    print(f'chunk {index}/{count}: {len(keys)} scenes')


def merge(work_dir):
    work_dir = Path(work_dir)
    # Chunk outputs are named chunkNNN-<policy>.pkl by apply_policies.py.
    by_policy = defaultdict(list)
    for path in sorted((work_dir / 'preds').glob('chunk*-*.pkl')):
        match = re.fullmatch(r'chunk\d+-(.+)\.pkl', path.name)
        by_policy[match.group(1)].append(path)
    by_policy['gt'] = sorted((work_dir / 'chunks').glob('gt*.pkl'))
    expected = len(by_policy['gt'])
    missing = {policy: expected - len(paths) for policy, paths in by_policy.items() if len(paths) != expected}
    if missing:
        sys.exit(f'Missing chunk predictions (policy: count missing): {missing}')

    out_dir = work_dir / 'merged'
    out_dir.mkdir(parents=True, exist_ok=True)
    for policy, paths in by_policy.items():
        merged = {}
        for path in paths:
            with open(path, 'rb') as f:
                merged.update(pickle.load(f))
        with open(out_dir / f'{policy}.pkl', 'wb') as f:
            pickle.dump(merged, f)
        print(f'{policy}: {len(paths)} chunks, {len(merged)} scenes')


if __name__ == '__main__':
    if sys.argv[1] == 'split':
        split(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    elif sys.argv[1] == 'merge':
        merge(sys.argv[2])
    else:
        sys.exit(__doc__)
