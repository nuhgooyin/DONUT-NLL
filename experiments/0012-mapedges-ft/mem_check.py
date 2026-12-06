"""Peak GPU memory of one 0012 fine-tune step (forward, loss, backward, AdamW) on the worst batches.

Batches (--batches worst): the 8 scenes with the most agents and the 8 with the most map points,
from a slurm/scan_scenes.py TSV. --batches mixed: the most crowded scene alone, and the 1 or 2 most
crowded scenes with random others in a batch of 8 (a training batch can hold them; 8 crowded ones
can't fit even with the released settings). Model: the released settings with --checkpoint_social, initialised from
the released checkpoint, once per road-edge setting below. Run from the experiment folder:

  python experiments/0012-mapedges-ft/mem_check.py --scan scan_sub040.tsv --data_root data_sub040
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / 'slurm'))
import train_donut_nll  # noqa: E402
from bench_memory import train_step  # noqa: E402
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from datasets import WaymoDataset  # noqa: E402
from predictors import DonutNLL  # noqa: E402

REL = 'ckpts/donut-nll/epoch=29-step=228300.ckpt'
SETTINGS = [   # (label, extra train_donut_nll.py arguments)
    ('released (anchor, cap 100 index order, edge_limit 0.997)', ['--edge_limit', '0.997']),
    ('A1+A4 (anchor, no cap, edge_limit 1)', ['--road_max_degree', '0', '--edge_limit', '1']),
    ('A1+A2+A4 (nearest_point, no cap, edge_limit 1)',
     ['--road_edges', 'nearest_point', '--road_max_degree', '0', '--edge_limit', '1']),
    ('A1+A2+A4 (nearest_point, cap 300, edge_limit 1)',
     ['--road_edges', 'nearest_point', '--road_max_degree', '300', '--edge_limit', '1']),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scan', required=True)
    p.add_argument('--data_root', default='data_sub040')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--batches', choices=['worst', 'mixed'], default='worst')
    a = p.parse_args()

    torch.set_float32_matmul_precision('medium')   # as in train_donut_nll.py
    gpu = torch.cuda.get_device_properties(0)
    print(f'GPU: {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB', flush=True)
    rows = [l.rstrip('\n').split('\t') for l in open(a.scan)]
    rows = [(int(i), int(ag), int(pt)) for i, _, ag, pt in rows]
    by_agents = [r[0] for r in sorted(rows, key=lambda r: -r[1])]
    if a.batches == 'worst':
        worst = {
            'agents': by_agents[:a.batch_size],
            'map_points': [r[0] for r in sorted(rows, key=lambda r: -r[2])[:a.batch_size]],
        }
    else:
        rnd = random.Random(0).sample(range(len(rows)), a.batch_size)
        worst = {
            'top1_alone': by_agents[:1],
            'top1_plus_random': by_agents[:1] + rnd[:a.batch_size - 1],
            'top2_plus_random': by_agents[:2] + rnd[:a.batch_size - 2],
        }
    ds = WaymoDataset(root=str(Path(a.data_root) / 'waymo'), split='train', transform=DEFAULT_WAYMO_TRANSFORM)
    for k, idx in worst.items():
        print(f'worst by {k}: agents {[rows[i][1] for i in idx]} map points {[rows[i][2] for i in idx]}')
    state = torch.load(REL, map_location='cpu', weights_only=False)['state_dict']

    results = []
    for label, extra in SETTINGS:
        sys.argv = ['train_donut_nll.py', '--dataset', 'waymo', '--checkpoint_social', *extra]
        args = train_donut_nll.load_args()
        args.data_root = Path(a.data_root) / 'waymo'
        args.t_hist, args.t_pred, args.max_epochs, args.decay_epochs = 11, 80, 3, 3
        model = DonutNLL(**vars(args))
        model.load_state_dict(state, strict=True)
        model = model.cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
        r = {'setting': label}
        for k, idx in worst.items():
            batch = next(iter(DataLoader([ds[i] for i in idx], batch_size=len(idx)))).cuda()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                loss = train_step(model, opt, batch, 'fp32')
                r[k] = {'peak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        'loss_finite': bool(torch.isfinite(torch.tensor(loss)))}
            except torch.OutOfMemoryError:
                r[k] = 'OOM'
            opt.zero_grad(set_to_none=True)
            del batch
        print(json.dumps(r), flush=True)
        results.append(r)
        del model, opt
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
