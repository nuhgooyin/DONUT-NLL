"""CPU check of paired sampling (TrajectoryDistribution.sample_t_paired) on the first scenes of shard 0.

1. An all-ones calibration (and a second copy of the default) gives exactly the default's samples.
2. The default's mode frequencies match the mixture weights: a variant with T = 1 and spreads x0 picks
   the same modes as the default and puts every sample on its mode's mean, so its modes can be read off.
3. A real calibration changes the samples; von Mises changes only headings, not positions.
Run from a patched code copy: python check_paired.py <n_scenes> <num_samples>
"""
import glob, os, pickle, sys
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
from torch_geometric.data import Batch, HeteroData  # noqa: E402
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from predictors import DonutNLL  # noqa: E402

n_scenes, S = int(sys.argv[1]), int(sys.argv[2])
torch.manual_seed(0)
model = DonutNLL.load_from_checkpoint('ckpts/donut-nll/epoch=29-step=228300.ckpt', map_location='cpu').eval()
files = sorted(glob.glob('data/waymo/processed/val/scenario_*.pkl'))[:n_scenes]
ok = True
zs, n_agents = [], 0
for f in files:
    batch = Batch.from_data_list([DEFAULT_WAYMO_TRANSFORM(HeteroData(pickle.load(open(f, 'rb'))))])
    with torch.no_grad():
        pred = model(batch)[-1][0]
    pred = pred[batch['agent']['category'] >= 3]
    N, K = pred.logits.shape[:2]
    n_agents += N
    one = torch.ones(N)
    cal = {'T': 1.5 * one, 'long': 1.1 * one, 'lat': 1.2 * one}
    for t in (29, 49, 79):
        out = pred.sample_t_paired(t, S, [
            (None, 'mean'),                                         # 0 default
            ({'T': one, 'long': one, 'lat': one}, 'mean'),          # 1 all ones
            (None, 'mean'),                                         # 2 default again
            ({'T': one, 'long': 0 * one, 'lat': 0 * one}, 'mean'),  # 3 zero spread: modes readable
            (cal, 'mean'),                                          # 4 real calibration
            (None, 'vonmises'),                                     # 5 von Mises headings
        ])
        (p0, h0), (p1, h1), (p2, h2), (p3, _), (p4, h4), (p5, h5) = out
        ok &= torch.equal(p0, p1) and torch.equal(h0, h1) and torch.equal(p0, p2) and torch.equal(h0, h2)
        ok &= not torch.equal(p0, p4) and torch.equal(p0, p5) and not torch.equal(h0, h5)
        # mode of each sample of variant 3 = the mode mean it sits on
        loc = pred.position.loc[:, :, t]                                   # [N, K, 2]
        d = torch.linalg.norm(p3[:, :, None, :] - loc[:, None, :, :], dim=-1)   # [N, S, K]
        mode = d.argmin(-1)
        assert float(d.min(-1).values.max()) < 1e-4, 'zero-spread samples are not on a mode mean'
        freq = torch.stack([(mode == k).float().mean(1) for k in range(K)], 1)  # [N, K]
        pi = torch.softmax(pred.logits[:, :, t], dim=1)
        se = torch.sqrt(pi * (1 - pi) / S).clamp(min=1e-6)
        zs.append(((freq - pi) / se)[pi > 0.01].flatten())
z = torch.cat(zs).numpy()
print(f'{len(files)} scenes, {n_agents} targets, {S} samples, 3 steps')
print('1/3. all-ones = default, repeated default identical, calibration changes samples, '
      'von Mises changes only headings:', 'PASS' if ok else 'FAIL')
print(f'2. mode frequency vs weight (z-scores over {len(z)} agent-mode pairs with weight > 0.01): '
      f'mean {z.mean():+.3f}, sd {z.std():.3f}, |z| > 3: {(np.abs(z) > 3).mean():.2%} (expect ~0, ~1, ~0.3%)')
ok &= abs(z.mean()) < 0.1 and 0.85 < z.std() < 1.15
print('PASS' if ok else 'FAIL')
