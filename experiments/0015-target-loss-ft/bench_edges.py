"""0015 stage 0: training-step time of one code copy and edge setting on 1 GPU (batch 8, --checkpoint_social,
fp32, released weights): median over seeded random batches of data_sub040, after warm-up.

  python bench_edges.py <code dir> <data_root> <label> [--road_max_degree 100] [--steps 40]
"""
import argparse, os, random, sys, time
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument('code'); p.add_argument('data_root'); p.add_argument('label')
p.add_argument('--road_max_degree', type=int, default=None); p.add_argument('--steps', type=int, default=40)
p.add_argument('--batch_size', type=int, default=8)
a = p.parse_args()
sys.path.insert(0, a.code); sys.path.insert(0, os.path.join(a.code, 'slurm'))
import train_donut_nll  # noqa: E402
from bench_memory import train_step  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from datasets import WaymoDataset  # noqa: E402
from predictors import DonutNLL  # noqa: E402

torch.set_float32_matmul_precision('medium')
argv = ['train_donut_nll.py', '--dataset', 'waymo', '--checkpoint_social', '--edge_limit', '1']
if a.road_max_degree is not None:
    argv += ['--road_max_degree', str(a.road_max_degree)]
sys.argv = argv
args = train_donut_nll.load_args()
args.data_root = Path(a.data_root) / 'waymo'
args.t_hist, args.t_pred, args.max_epochs, args.decay_epochs = 11, 80, 3, 3
model = DonutNLL(**vars(args))
state = torch.load(os.path.join(a.code, 'ckpts/donut-nll/epoch=29-step=228300.ckpt'), map_location='cpu', weights_only=False)
model.load_state_dict(state['state_dict'], strict=True)
model = model.cuda().train()
opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
ds = WaymoDataset(root=str(args.data_root), split='train', transform=DEFAULT_WAYMO_TRANSFORM)
rng = random.Random(0)
idx = rng.sample(range(len(ds)), (a.steps + 3) * a.batch_size)
times = []
for s in range(a.steps + 3):
    batch = next(iter(DataLoader([ds[i] for i in idx[s * a.batch_size:(s + 1) * a.batch_size]], batch_size=a.batch_size))).cuda()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    train_step(model, opt, batch, 'fp32')
    torch.cuda.synchronize()
    if s >= 3:
        times.append(time.perf_counter() - t0)
times.sort()
print(f'{a.label}: median step {times[len(times) // 2]:.3f} s, mean {sum(times) / len(times):.3f} s over {len(times)} '
      f'steps (batch {a.batch_size}, 1 GPU); peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
