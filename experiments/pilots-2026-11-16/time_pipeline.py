# Rough CPU timing of the evaluation path on a few validation scenes: transform, forward pass, sampling as sample_donut_nll.py does it,
# and sampling that draws only what is kept. Inference only, released checkpoint.
import os, sys, pickle, glob, time
import numpy as np, torch
REPO = os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL'); sys.path.insert(0, REPO)
from torch_geometric.data import HeteroData, Batch
from datamodules import DEFAULT_WAYMO_TRANSFORM
from predictors import DonutNLL
torch.manual_seed(0)
model = DonutNLL.load_from_checkpoint(os.path.join(REPO, 'ckpts/donut-nll/epoch=29-step=228300.ckpt'), map_location='cpu').eval()
files = sorted(glob.glob(os.path.join(REPO, 'data/waymo/processed/val/scenario_*.pkl')))
lo, hi, S = int(sys.argv[1]), int(sys.argv[2]), 3000
T = dict(load=0., transform=0., forward=0., sample_script=0., sample_once=0.); n = 0; ntg = 0; nag = 0
for si in range(lo, hi):
    t = time.time(); raw = HeteroData(pickle.load(open(files[si], 'rb'))); T['load'] += time.time() - t
    t = time.time(); data = DEFAULT_WAYMO_TRANSFORM(raw); T['transform'] += time.time() - t
    batch = Batch.from_data_list([data])
    t = time.time()
    with torch.no_grad():
        pred = model(batch)[-1][0]
    T['forward'] += time.time() - t
    a = batch['agent']; ev = (a['category'] >= 3)
    if ev.sum() == 0: continue
    sp = pred[ev]; k = int(ev.sum()); ntg += k; nag += a['category'].shape[0]; n += 1
    # as in sample_donut_nll.py: for every target, for every horizon, draw for all targets, all modes, all 80 steps
    t = time.time()
    for ai in range(k):
        for step in (29, 49, 79):
            p, h = sp.sample_t(step, S); _ = p[ai].numpy()
    T['sample_script'] += time.time() - t
    # one call per horizon for the whole scene (still all modes and steps inside sample_t)
    t = time.time()
    for step in (29, 49, 79):
        p, h = sp.sample_t(step, S); _ = p.numpy()
    T['sample_once'] += time.time() - t
print('scenes', n, 'targets/scene %.1f' % (ntg / max(n, 1)), 'agents/scene %.1f' % (nag / max(n, 1)))
for k_, v in T.items(): print('%-14s %.3f s/scene' % (k_, v / max(n, 1)))
