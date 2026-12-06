"""Find what uses GPU memory in agent-heavy scenes during a DONUT-NLL training step.

1. Scaling: peak memory of one training step (batch size 1, fp32) for scenes spread over the
   range of agent counts, plus the number of attention edges per attention type.
2. Breakdown: for the scene with the most agents, a torch.profiler memory profile grouped by
   operation and source line, to see which layer allocates the most.

  python slurm/profile_memory.py --data_root data --split train --out profile.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench_memory  # noqa: E402  (reuses build_model, scene_sizes, train_step)
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from datasets import WaymoDataset  # noqa: E402
from layers import donut_attentions  # noqa: E402

EDGE_COUNTS = defaultdict(int)


def count_edges(cls):
    original = cls.create_edges

    def wrapped(*args, **kwargs):
        edges = original(*args, **kwargs)
        # RoadAttention.create_edges returns a tuple; the first element is the edge index.
        index = edges[0] if isinstance(edges, tuple) else edges
        EDGE_COUNTS[cls.__name__] += int(index.shape[1])
        return edges

    cls.create_edges = staticmethod(wrapped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--split', default='train')
    parser.add_argument('--num_scaling_scenes', type=int, default=12)
    parser.add_argument('--out', default='profile_memory.json')
    parser.add_argument('--checkpoint_social', action='store_true',
                        help='activation checkpointing in SocialAttention (model flag of the same name)')
    parser.add_argument('--no_profile', action='store_true', help='skip the torch.profiler breakdown')
    args = parser.parse_args()

    torch.set_float32_matmul_precision('medium')
    for name in ('TemporalAttention', 'RoadAttention', 'SocialAttention', 'ModeAttention'):
        count_edges(getattr(donut_attentions, name))

    dataset = WaymoDataset(
        root=str(Path(args.data_root) / 'waymo'), split=args.split, transform=DEFAULT_WAYMO_TRANSFORM
    )
    sizes = sorted(bench_memory.scene_sizes(dataset), key=lambda s: s[2])  # by agent count
    model = bench_memory.build_model(args.data_root, args.checkpoint_social).cuda().train()
    print(f'checkpoint_social={args.checkpoint_social}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    def batch_of(i):
        return next(iter(DataLoader([dataset[i]], batch_size=1))).cuda()

    # 1. Scaling with agent count: evenly spaced scenes by agent-count rank, always incl. the largest.
    n = len(sizes)
    picks = sorted({round(k * (n - 1) / (args.num_scaling_scenes - 1)) for k in range(args.num_scaling_scenes)})
    scaling = []
    for rank in picks:
        idx, map_points, agents = sizes[rank]
        EDGE_COUNTS.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            bench_memory.train_step(model, optimizer, batch_of(idx), 'fp32')
            peak = torch.cuda.max_memory_allocated() / 2**30
        except torch.OutOfMemoryError:
            peak = 'OOM'
        optimizer.zero_grad(set_to_none=True)
        row = {'scene': idx, 'agents': agents, 'map_points': map_points, 'peak_gib': peak,
               'edges': dict(EDGE_COUNTS)}
        scaling.append(row)
        print(json.dumps(row), flush=True)

    if args.no_profile:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump({'checkpoint_social': args.checkpoint_social, 'scaling': scaling}, f, indent=2)
        print(f'wrote {args.out}')
        return

    # 2. Memory breakdown for the scene with the most agents.
    idx = sizes[-1][0]
    torch.cuda.empty_cache()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        profile_memory=True, record_shapes=True, with_stack=True,
    ) as prof:
        try:
            bench_memory.train_step(model, optimizer, batch_of(idx), 'fp32')
            status = 'ok'
        except torch.OutOfMemoryError:
            status = 'OOM'
    optimizer.zero_grad(set_to_none=True)
    table = prof.key_averages(group_by_stack_n=6).table(
        sort_by='self_cuda_memory_usage', row_limit=25, max_src_column_width=120
    )
    print(f'\n=== memory profile, scene {idx} ({sizes[-1][2]} agents): {status}\n{table}', flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'checkpoint_social': args.checkpoint_social, 'scaling': scaling,
                   'profile_scene': idx, 'profile_status': status}, f, indent=2)
    with open(Path(args.out).with_suffix('.txt'), 'w') as f:
        f.write(table)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
