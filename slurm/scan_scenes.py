"""Scan a processed Waymo split for scene sizes after DEFAULT_WAYMO_TRANSFORM (as training sees them).

Agent count drives SocialAttention memory roughly quadratically (EXPERIMENTS.md 0002/0003), so the
most crowded scenes decide whether a batch size is safe. Prints percentiles and the largest scenes,
and writes all sizes to --out as TSV (index, scenario file, agents, map points).

  python slurm/scan_scenes.py --data_root data --split train --workers 40 --out scan.tsv
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from datasets import WaymoDataset  # noqa: E402

_DATASET = None


def _init(root, split):
    global _DATASET
    _DATASET = WaymoDataset(root=root, split=split, transform=DEFAULT_WAYMO_TRANSFORM)


def _size(i):
    data = _DATASET[i]
    return i, int(data['agent']['num_nodes']), int(data['map_point']['num_nodes'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--split', default='train')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--top', type=int, default=20)
    parser.add_argument('--out', default='scan_scenes.tsv')
    args = parser.parse_args()

    root = str(Path(args.data_root) / 'waymo')
    names = WaymoDataset(root=root, split=args.split).processed_file_names
    with Pool(args.workers, initializer=_init, initargs=(root, args.split)) as pool:
        rows = sorted(pool.imap_unordered(_size, range(len(names)), chunksize=64))

    with open(args.out, 'w') as f:
        for i, agents, points in rows:
            f.write(f'{i}\t{names[i]}\t{agents}\t{points}\n')

    agents = sorted(r[1] for r in rows)
    n = len(agents)
    pct = {p: agents[min(n - 1, int(p / 100 * n))] for p in (50, 90, 99, 99.9)}
    print(f'{n} scenes; agents p50={pct[50]} p90={pct[90]} p99={pct[99]} p99.9={pct[99.9]} max={agents[-1]}')
    for lim in (150, 200, 228, 300, 400):
        print(f'  scenes with > {lim} agents: {sum(a > lim for a in agents)}')
    print(f'top {args.top} by agents:')
    for i, a, p in sorted(rows, key=lambda r: -r[1])[:args.top]:
        print(f'  {names[i]}  agents={a}  map_points={p}')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
