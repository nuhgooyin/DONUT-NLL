"""0014: per-target mixture parameters at 3, 5 and 8 s, for fitting the calibration by likelihood.

For every target (category >= 3, valid at step 10) and horizon with valid truth, stores what the
2026-11-16 pilot (experiments/pilots-2026-11-16/calib_pilot.py) stored, plus the agent type and the
scene's split part: per-mode logits, the truth's along/across-path error in each mode's frame, and the
generalized-Gaussian scales and shapes of both axes. Run from a patched code copy:

  python experiments/0014-calib/calib_records.py --data_root <root> --out records.npz [--road_max_degree 100]

Split part per scene (0004's split, slurm/split_val.py): 0 = screen quarter (h % 4 == 0),
2 = tune half outside the screen quarter (h % 4 == 2, fitted on), 1/3 = report half (odd).
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.getcwd())
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from datasets import WaymoDataset  # noqa: E402
from predictors import DonutNLL  # noqa: E402

STEPS = (29, 49, 79)
REL = 'ckpts/donut-nll/epoch=29-step=228300.ckpt'


def part_of(scenario_id):
    return int(hashlib.md5(scenario_id.encode()).hexdigest(), 16) % 4


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--ckpt', default=REL)
    p.add_argument('--road_max_degree', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--limit', type=int, default=None, help='first N scenes only')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()

    torch.manual_seed(0)
    over = {} if a.road_max_degree is None else {'road_max_degree': a.road_max_degree}
    model = DonutNLL.load_from_checkpoint(a.ckpt, map_location='cpu', **over).eval().to(a.device)
    print('model overrides:', over or 'none', '| device', a.device, flush=True)
    ds = WaymoDataset(root=os.path.join(a.data_root, 'waymo'), split='val', transform=DEFAULT_WAYMO_TRANSFORM)
    if a.limit:
        ds = ds[:a.limit]
    loader = DataLoader(ds, batch_size=a.batch_size, num_workers=4)

    cols = {k: [] for k in ('scene', 'part', 't', 'typ', 'el', 'et', 'sl', 'st', 'pl', 'pt', 'lg')}
    scenes = []
    t0 = time.time()
    for bi, batch in enumerate(loader):
        batch = batch.to(a.device)
        with torch.no_grad():
            pred = model(batch)[-1][0]
        ag = batch['agent']
        P = pred.position
        gt = ag['position'][:, 11:, :2]
        val = ag['valid_mask'][:, 11:]
        r = gt.unsqueeze(1) - P.loc
        c, s = torch.cos(P.heading), torch.sin(P.heading)
        el = r[..., 0] * c + r[..., 1] * s
        et = -r[..., 0] * s + r[..., 1] * c
        tgt = (ag['category'] >= 3) & ag['valid_mask'][:, 10]
        sid = [str(x) for x in batch.scenario_id]
        for t in STEPS:
            m = tgt & val[:, t]
            idx = torch.where(m)[0]
            if len(idx) == 0:
                continue
            b = ag['batch'][idx].cpu().numpy()
            cols['scene'].append(np.array([len(scenes) + int(x) for x in b]))
            cols['part'].append(np.array([part_of(sid[int(x)]) for x in b], dtype=np.int8))
            cols['t'].append(np.full(len(idx), t, dtype=np.int8))
            cols['typ'].append(ag['type'][idx].cpu().numpy().astype(np.int8))
            for k, v in (('el', el), ('et', et), ('sl', P.long_axis.scale), ('st', P.lat_axis.scale),
                         ('pl', P.long_axis.shape), ('pt', P.lat_axis.shape), ('lg', pred.logits)):
                cols[k].append(v[idx, :, t].float().cpu().numpy())
        scenes += sid
        if bi % 200 == 0:
            print(f'{len(scenes)} scenes, {time.time() - t0:.0f} s', flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out['scene_ids'] = np.array(scenes)
    np.savez_compressed(a.out, **out)
    typ, n = np.unique(out['typ'], return_counts=True)
    print(f'saved {len(out["t"])} records from {len(scenes)} scenes to {a.out} in {time.time() - t0:.0f} s; '
          f'types {dict(zip(typ.tolist(), n.tolist()))}; parts {np.bincount(out["part"]).tolist()}')


if __name__ == '__main__':
    main()
