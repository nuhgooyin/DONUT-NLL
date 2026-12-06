"""0015 stage 0: is the fast capped edge search (patches/fast_capped_edges.patch) exact?

Runs the released model with --road_max_degree 100 from the fast code copy; every RoadAttention.create_edges
call is also computed by 0013's implementation (the reference code copy, without the fast patch), and the
edge tensors and pl_rel must be identical. Also times both implementations on the same inputs.

  python check_edges_fast.py <fast code dir> <ref code dir> <scene dir or file list> <n scenes> <batch size> [--device cuda]
"""
import argparse, glob, importlib.util, os, pickle, sys, time
import torch

p = argparse.ArgumentParser()
p.add_argument('fast'); p.add_argument('ref'); p.add_argument('scenes'); p.add_argument('n', type=int)
p.add_argument('batch', type=int); p.add_argument('--device', default='cpu')
p.add_argument('--ckpt', default='ckpts/donut-nll/epoch=29-step=228300.ckpt')
a = p.parse_args()

sys.path.insert(0, a.fast)
from torch_geometric.data import Batch, HeteroData  # noqa: E402
from datamodules import DEFAULT_WAYMO_TRANSFORM  # noqa: E402
from predictors import DonutNLL  # noqa: E402
import layers.donut_attentions as DA  # noqa: E402

spec = importlib.util.spec_from_file_location('ref_donut_attentions', os.path.join(a.ref, 'layers', 'donut_attentions.py'))
REF = importlib.util.module_from_spec(spec); spec.loader.exec_module(REF)
fast_fn, ref_fn = DA.RoadAttention.create_edges, REF.RoadAttention.create_edges
stats = dict(calls=0, edges=0, mismatch=0, t_fast=0.0, t_ref=0.0)


def sync():
    if a.device == 'cuda':
        torch.cuda.synchronize()


def checked(*args, **kw):
    sync(); t0 = time.perf_counter()
    e, rel = fast_fn(*args, **kw)
    sync(); t1 = time.perf_counter()
    e_r, rel_r = ref_fn(*args, **kw)
    sync(); t2 = time.perf_counter()
    stats['t_fast'] += t1 - t0; stats['t_ref'] += t2 - t1
    stats['calls'] += 1; stats['edges'] += e.shape[1]
    if not (torch.equal(e, e_r) and torch.equal(rel, rel_r)):
        stats['mismatch'] += 1
        if stats['mismatch'] <= 3:
            print('MISMATCH: edges', e.shape, e_r.shape,
                  'same set' if e.shape == e_r.shape and torch.equal(e.sort(1).values, e_r.sort(1).values) else '')
    return e, rel


DA.RoadAttention.create_edges = staticmethod(checked)
model = DonutNLL.load_from_checkpoint(os.path.join(a.fast, a.ckpt), map_location='cpu', road_max_degree=100).eval().to(a.device)
files = (sorted(glob.glob(os.path.join(a.scenes, 'scenario_*.pkl'))) if os.path.isdir(a.scenes)
         else [l.strip() for l in open(a.scenes) if l.strip()])[:a.n]
for i in range(0, len(files), a.batch):
    batch = Batch.from_data_list([DEFAULT_WAYMO_TRANSFORM(HeteroData(pickle.load(open(f, 'rb')))) for f in files[i:i + a.batch]])
    with torch.no_grad():
        model(batch.to(a.device))
print(f'{len(files)} scenes, batch {a.batch}, {a.device}: {stats["calls"]} create_edges calls, {stats["edges"]:,} edges, '
      f'{stats["mismatch"]} mismatches; time fast {stats["t_fast"]:.2f} s, 0013 {stats["t_ref"]:.2f} s')
print('PASS' if stats['mismatch'] == 0 and stats['calls'] else 'FAIL')
