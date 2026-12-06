"""Measure peak GPU memory and training speed of DONUT-NLL per batch size and precision.

For each (precision, batch size) it runs full training steps (forward, loss, backward, AdamW step)
the way Lightning's training_step does, on:
  - worst-case batches: the B largest scenes by map points, and the B largest by agents
    (large scenes are what ran out of memory on 44 GB GPUs), and
  - random batches, timed after a few warm-up steps, for scenes per second.
Out-of-memory errors and non-finite losses are recorded as results, not raised.

  python slurm/bench_memory.py --data_root data --split train --batch_sizes 2 4 8 \
      --precisions fp32 bf16 --steps 30 --out bench.json [--checkpoint_social]

bf16 means torch.autocast(bfloat16) around forward and loss, as Lightning's 'bf16-mixed' does.
This benchmark only measures speed and memory; whether bf16 keeps accuracy is a separate check.
"""
import argparse
import json
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train_donut_nll  # noqa: E402  (sets up imports the same way training does)
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from datasets import WaymoDataset  # noqa: E402
from predictors import DonutNLL  # noqa: E402


def build_model(data_root, checkpoint_social=False):
    # Same arguments as train_donut_nll.py with its defaults for Waymo.
    sys.argv = ['train_donut_nll.py', '--dataset', 'waymo']
    if checkpoint_social:
        sys.argv.append('--checkpoint_social')
    args = train_donut_nll.load_args()
    args.data_root = Path(data_root) / 'waymo'
    args.t_hist, args.t_pred, args.max_epochs, args.decay_epochs = 11, 80, 30, 32
    return DonutNLL(**vars(args))


def scene_sizes(dataset):
    sizes = []
    for i in range(len(dataset)):
        data = dataset[i]
        sizes.append((i, int(data['map_point']['num_nodes']), int(data['agent']['num_nodes'])))
    return sizes


def train_step(model, optimizer, batch, precision):
    batch = deepcopy(batch)  # training_step deep-copies the batch too
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
        traj_distrs = model(batch)
        loss = model.compute_loss(batch, traj_distrs)['loss']
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def run_config(model, dataset, sizes, precision, batch_size, steps, seed):
    device = torch.device('cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    result = {'precision': precision, 'batch_size': batch_size}

    def collate(indices):
        return next(iter(DataLoader([dataset[i] for i in indices], batch_size=len(indices)))).to(device)

    # Worst-case batches.
    for key, col in (('worst_map_points', 1), ('worst_agents', 2)):
        idx = [s[0] for s in sorted(sizes, key=lambda s: -s[col])[:batch_size]]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            loss = train_step(model, optimizer, collate(idx), precision)
            result[key] = {
                'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
                'loss_finite': bool(torch.isfinite(torch.tensor(loss))),
            }
        except torch.OutOfMemoryError:
            result[key] = 'OOM'
        except Exception as e:  # e.g. an op without bf16 support
            result[key] = f'ERROR: {type(e).__name__}: {e}'.splitlines()[0][:300]
        optimizer.zero_grad(set_to_none=True)

    # Random batches for throughput.
    rng = random.Random(seed)
    order = list(range(len(dataset)))
    rng.shuffle(order)
    batches = [order[i:i + batch_size] for i in range(0, len(order) - batch_size + 1, batch_size)]
    warmup = 3
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times, nonfinite = [], 0
    try:
        for step, idx in enumerate(batches[:warmup + steps]):
            batch = collate(idx)
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss = train_step(model, optimizer, batch, precision)
            torch.cuda.synchronize()
            if step >= warmup:
                times.append(time.perf_counter() - start)
            nonfinite += not torch.isfinite(torch.tensor(loss))
        times.sort()
        median = times[len(times) // 2]
        result['random'] = {
            'steps_timed': len(times),
            'median_step_s': median,
            'scenes_per_s': batch_size / median,
            'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
            'nonfinite_losses': nonfinite,
        }
    except torch.OutOfMemoryError:
        result['random'] = f'OOM at step {step}'
    except Exception as e:
        result['random'] = f'ERROR: {type(e).__name__}: {e}'.splitlines()[0][:300]
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--split', default='train')
    parser.add_argument('--batch_sizes', type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument('--precisions', nargs='+', default=['fp32', 'bf16'])
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='bench_memory.json')
    parser.add_argument('--checkpoint_social', action='store_true',
                        help='activation checkpointing in SocialAttention (model flag of the same name)')
    args = parser.parse_args()

    torch.set_float32_matmul_precision('medium')  # as in train_donut_nll.py
    torch.manual_seed(args.seed)
    gpu = torch.cuda.get_device_properties(0)
    print(f'GPU: {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB | torch {torch.__version__}')

    dataset = WaymoDataset(
        root=str(Path(args.data_root) / 'waymo'), split=args.split, transform=DEFAULT_WAYMO_TRANSFORM
    )
    sizes = scene_sizes(dataset)
    by_map = sorted(sizes, key=lambda s: -s[1])
    print(f'{len(dataset)} scenes; largest after transforms: map_points={by_map[0][1]} '
          f'agents={max(s[2] for s in sizes)}')

    model = build_model(args.data_root, args.checkpoint_social).cuda().train()
    print(f'checkpoint_social={args.checkpoint_social}')
    results = []
    for precision in args.precisions:
        for batch_size in args.batch_sizes:
            r = run_config(model, dataset, sizes, precision, batch_size, args.steps, args.seed)
            results.append(r)
            print(json.dumps(r), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'gpu': gpu.name, 'gpu_gib': gpu.total_memory / 2**30,
                   'checkpoint_social': args.checkpoint_social, 'results': results}, f, indent=2)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
