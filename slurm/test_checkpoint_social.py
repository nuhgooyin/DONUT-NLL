"""Check that --checkpoint_social leaves training numerically unchanged.

For each test batch, runs the same training step (train() mode, deep-copied batch, forward,
compute_loss, backward, then one AdamW step from DonutNLL.configure_optimizers) three times from
identical initial weights and identical RNG state:

  A  flag off
  A' flag off again   (measures the GPU's own run-to-run noise: PyG scatter-add uses atomics)
  B  flag on

and compares loss, every parameter gradient and every updated weight, A vs B and A vs A'.
The flag counts as numerically equivalent when A-vs-B differences are no larger than the A-vs-A'
noise floor. With --deterministic the noise floor should be (near) zero, so A vs B should be too.
--init loads a checkpoint (e.g. the released one) instead of a fresh random init; a random-init
model is chaotic through the 9 autoregressive decoding steps, so tiny noise is amplified there.

  python slurm/test_checkpoint_social.py --data_root data --split train --deterministic \
      [--init ckpts/donut-nll/epoch=29-step=228300.ckpt] --out bench/equiv.json
"""
import argparse
import json
import os
import sys
import warnings
from copy import deepcopy
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench_memory  # noqa: E402
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from datasets import WaymoDataset  # noqa: E402
from layers import SocialAttention  # noqa: E402


def set_flag(model, on):
    n = 0
    for m in model.modules():
        if isinstance(m, SocialAttention):
            m.checkpoint = on
            n += 1
    return n


def run(model, init_state, init_p2qe, batch, flag, seed):
    model.load_state_dict(init_state)
    model.proposer.p2qe = deepcopy(init_p2qe[0])
    if model.refine:
        model.refiner.p2qe = deepcopy(init_p2qe[1])
    set_flag(model, flag)
    model.train()
    optimizer = model.configure_optimizers()[0][0]
    optimizer.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    b = deepcopy(batch)  # as training_step does
    traj_distrs = model(b)
    loss = model.compute_loss(b, traj_distrs)['loss']
    loss.backward()
    peak = torch.cuda.max_memory_allocated() / 2**30
    grads = {n: (p.grad.detach().cpu().clone() if p.grad is not None else None)
             for n, p in model.named_parameters()}
    optimizer.step()
    weights = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    del optimizer, traj_distrs, b
    return float(loss.detach()), grads, weights, peak


def compare(a, b):
    """Max abs diff, max per-tensor relative diff (inf-norm), global relative L2 diff."""
    max_abs, max_rel, worst = 0.0, 0.0, None
    num, den = 0.0, 0.0
    none_mismatch = []
    for n in a:
        if a[n] is None or b[n] is None:
            if (a[n] is None) != (b[n] is None):
                none_mismatch.append(n)
            continue
        d = (a[n].double() - b[n].double())
        da = float(d.abs().max()) if d.numel() else 0.0
        scale = float(a[n].double().abs().max()) if d.numel() else 0.0
        rel = da / scale if scale > 0 else (0.0 if da == 0 else float('inf'))
        max_abs = max(max_abs, da)
        if rel > max_rel:
            max_rel, worst = rel, n
        num += float((d ** 2).sum())
        den += float((a[n].double() ** 2).sum())
    return {'max_abs': max_abs, 'max_rel_per_tensor': max_rel, 'worst_tensor': worst,
            'global_rel_l2': (num ** 0.5) / (den ** 0.5) if den > 0 else 0.0,
            'grad_none_mismatch': none_mismatch}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--split', default='train')
    parser.add_argument('--crowded_index', type=int, default=29)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--matmul_precision', default='medium',
                        help="'medium' as in train_donut_nll.py (TF32); 'highest' for strict fp32")
    parser.add_argument('--deterministic', action='store_true',
                        help='torch.use_deterministic_algorithms(True, warn_only=True) to remove '
                             'kernel-scheduling noise (atomic scatter-adds); ops without a '
                             'deterministic kernel are listed in the output')
    parser.add_argument('--init', default='random',
                        help="'random' (seeded fresh init, as a new training run) or a checkpoint "
                             "path whose state_dict is loaded as the initial weights")
    parser.add_argument('--out', default='bench/test_checkpoint_social.json')
    args = parser.parse_args()

    nondet_ops = set()
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        warnings.simplefilter('always')
        original_showwarning = warnings.showwarning

        def record(message, category, filename, lineno, file=None, line=None):
            text = str(message)
            if 'does not have a deterministic implementation' in text:
                nondet_ops.add(text.split(' does not')[0])
            else:
                original_showwarning(message, category, filename, lineno, file, line)
        warnings.showwarning = record

    torch.set_float32_matmul_precision(args.matmul_precision)
    gpu = torch.cuda.get_device_properties(0)
    print(f'GPU: {gpu.name} | torch {torch.__version__} | matmul precision {args.matmul_precision}')

    dataset = WaymoDataset(root=str(Path(args.data_root) / 'waymo'), split=args.split,
                           transform=DEFAULT_WAYMO_TRANSFORM)
    crowded_agents = int(dataset[args.crowded_index]['agent']['num_nodes'])
    print(f'crowded scene index {args.crowded_index}: {crowded_agents} agents')

    g = torch.Generator().manual_seed(args.seed)
    perm = [i for i in torch.randperm(len(dataset), generator=g).tolist() if i != args.crowded_index]
    batches = {
        'ordinary_bs2': perm[:2],
        'ordinary_bs4': perm[2:6],
        'crowded_bs1': [args.crowded_index],
    }

    torch.manual_seed(args.seed)
    model = bench_memory.build_model(args.data_root, checkpoint_social=False).cuda()
    if args.init != 'random':
        ckpt = torch.load(args.init, map_location='cuda', weights_only=False)
        print('load_state_dict:', model.load_state_dict(ckpt['state_dict']))
    print(f'SocialAttention layers: {set_flag(model, False)}')
    init_state = deepcopy(model.state_dict())
    init_p2qe = (deepcopy(model.proposer.p2qe),
                 deepcopy(model.refiner.p2qe) if model.refine else None)

    results = {'gpu': gpu.name, 'torch': torch.__version__, 'matmul_precision': args.matmul_precision,
               'deterministic': args.deterministic, 'init': args.init,
               'crowded_index': args.crowded_index, 'crowded_agents': crowded_agents, 'batches': {}}
    for name, idx in batches.items():
        batch = next(iter(DataLoader([dataset[i] for i in idx], batch_size=len(idx)))).cuda()
        agents = int(batch['agent']['num_nodes'])
        la, ga, wa, pa = run(model, init_state, init_p2qe, batch, False, args.seed)
        la2, ga2, wa2, pa2 = run(model, init_state, init_p2qe, batch, False, args.seed)
        lb, gb, wb, pb = run(model, init_state, init_p2qe, batch, True, args.seed)
        r = {
            'scenes': idx, 'agents': agents,
            'loss_off': la, 'loss_off_repeat': la2, 'loss_on': lb,
            'loss_abs_diff_on_vs_off': abs(lb - la), 'loss_abs_diff_off_vs_off': abs(la2 - la),
            'loss_rel_diff_on_vs_off': abs(lb - la) / abs(la),
            'grad_on_vs_off': compare(ga, gb), 'grad_off_vs_off': compare(ga, ga2),
            'weight_after_adamw_on_vs_off': compare(wa, wb),
            'weight_after_adamw_off_vs_off': compare(wa, wa2),
            'weight_update_size_max_abs': max(float((wa[n] - init_state[n].cpu()).abs().max())
                                              for n in wa if wa[n].numel()),
            'peak_gib_off': pa, 'peak_gib_on': pb,
        }
        results['batches'][name] = r
        print(json.dumps({name: r}, indent=1), flush=True)
        del batch, ga, ga2, gb, wa, wa2, wb

    results['nondeterministic_ops_seen'] = sorted(nondet_ops)
    print('ops without a deterministic kernel:', sorted(nondet_ops))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
