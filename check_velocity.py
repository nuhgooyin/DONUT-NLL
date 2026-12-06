"""Does Waymo's measured velocity tell DONUT anything its positions don't?

Compares the measured velocity at the current step (t=10) with the velocity implied by
the last two positions, (pos[10] - pos[9]) / 0.1 s, for the target agents of processed
scenes. The position estimate lags the measurement by half a step, so differences of
about 0.1 m/s are expected even for perfect data; much larger ones mean the measurement
carries information the model doesn't currently see.

Run from the repo root (reads the processed pickles directly, no transforms):
    python check_velocity.py --root data/waymo --split val --every 20
"""
import argparse
from collections import defaultdict

import torch

from datasets import WaymoDataset

TYPES = {1: 'vehicle', 2: 'pedestrian', 3: 'cyclist'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/waymo')
    ap.add_argument('--split', default='val')
    ap.add_argument('--every', type=int, default=20, help='use every n-th scene')
    args = ap.parse_args()

    ds = WaymoDataset(args.root, args.split)
    diffs, speeds = defaultdict(list), defaultdict(list)
    for i in range(0, len(ds), args.every):
        a = ds[i]['agent']
        ok = (a['category'] > 0) & a['valid_mask'][:, 9] & a['valid_mask'][:, 10]
        if not ok.any():
            continue
        from_pos = (a['position'][ok, 10, :2] - a['position'][ok, 9, :2]) / 0.1
        measured = a['velocity'][ok, 10, :2]
        for t, d, s in zip(a['type'][ok].tolist(),
                           (from_pos - measured).norm(dim=-1).tolist(),
                           measured.norm(dim=-1).tolist()):
            diffs[t].append(d)
            speeds[t].append(s)

    print(f'{"type":11s}{"agents":>8s}{"median |diff|":>15s}{"p90 |diff|":>12s}'
          f'{"median speed":>14s}   (all m/s)')
    for t in sorted(diffs):
        d, s = torch.tensor(diffs[t]), torch.tensor(speeds[t])
        print(f'{TYPES.get(t, str(t)):11s}{len(d):8d}{d.median():15.3f}'
              f'{d.quantile(0.9):12.3f}{s.median():14.2f}')


if __name__ == '__main__':
    main()
