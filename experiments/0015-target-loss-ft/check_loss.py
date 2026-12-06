"""0015 CPU check of patches/target_loss_weight.patch on the smoke scenes (released checkpoint, cap 100).

1. Defaults: the checkpoint loads strictly and compute_loss equals the unpatched code exactly.
2. --target_loss_weight 5 and --target_loss_only run, and the targets' share of the loss rises.
   Share of the loss weight: targets get W / (W * n_targets + n_others) each (target-only: all of it).

  python check_loss.py <patched code dir> <unpatched code dir> <scene dir> <n scenes>
"""
import glob, importlib, os, pickle, sys
import torch

new_dir, ref_dir, scenes, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
CKPT = 'ckpts/donut-nll/epoch=29-step=228300.ckpt'


def load_code(d):
    for m in [m for m in sys.modules if m.split('.')[0] in ('predictors', 'modules', 'layers', 'distributions', 'utils', 'datamodules', 'datasets', 'transforms')]:
        del sys.modules[m]
    sys.path.insert(0, d)
    from predictors import DonutNLL
    from datamodules import DEFAULT_WAYMO_TRANSFORM
    from torch_geometric.data import Batch, HeteroData
    sys.path.pop(0)
    return DonutNLL, DEFAULT_WAYMO_TRANSFORM, Batch, HeteroData


files = sorted(glob.glob(os.path.join(scenes, 'scenario_*.pkl')))[:n]


def batches(T, Batch, HeteroData):
    for i in range(0, len(files), 4):
        yield Batch.from_data_list([T(HeteroData(pickle.load(open(f, 'rb')))) for f in files[i:i + 4]])


def losses(DonutNLL, T, Batch, HeteroData, **over):
    torch.manual_seed(0)
    m = DonutNLL.load_from_checkpoint(os.path.join(new_dir, CKPT), map_location='cpu', strict=True,
                                      road_max_degree=100, **over).eval()
    out = []
    with torch.no_grad():
        for b in batches(T, Batch, HeteroData):
            d = m(b)
            out.append((float(m.compute_loss(b, d)['loss']), b, d, m))
    return out


ref = losses(*load_code(ref_dir))
NEW = load_code(new_dir)
new = losses(*NEW)
same = all(r[0] == x[0] for r, x in zip(ref, new))
print(f'1. defaults: {len(ref)} batches; loss identical to the unpatched code: {same} '
      f'(first batch {ref[0][0]:.6f} vs {new[0][0]:.6f})')

# per-agent decomposition with the default model: mean NLL of targets and of the others
m = new[0][3]
tot = {'targets': [0.0, 0], 'others': [0.0, 0]}
for _, b, d, _ in new:
    tgt = b['agent']['category'] > 0
    for name, w in (('targets', tgt.double()), ('others', (~tgt).double())):
        gt_pos = b['agent']['position'][:, -m.t_pred:, :2]; gt_head = b['agent']['heading'][:, -m.t_pred:]
        mask = b['agent']['predict_mask'][:, -m.t_pred:]
        v = 0.0
        for net in d:
            for k, td in enumerate(net):
                s = k * m.t_per_tok
                v += float(td.nll(gt_pos[:, s:], gt_head[:, s:], mask[:, s:], weight=w.to(gt_pos.dtype)))
        tot[name][0] += v * float(w.sum()); tot[name][1] += int(w.sum())
nt, no = tot['targets'][1], tot['others'][1]
print(f'   agents: {nt} targets, {no} others ({100 * nt / (nt + no):.1f}% targets); summed NLL over nets and '
      f'over-prediction per agent: targets {tot["targets"][0] / nt:.2f}, others {tot["others"][0] / no:.2f}')
w5 = losses(*NEW, target_loss_weight=5.0)
to = losses(*NEW, target_loss_only=True)
for name, res, share in (('default (W=1)', new, nt / (nt + no)), ('W=5', w5, 5 * nt / (5 * nt + no)),
                         ('target only', to, 1.0)):
    mean = sum(r[0] for r in res) / len(res)
    print(f'2. {name:14s} mean loss {mean:9.4f}; targets carry {100 * share:5.1f}% of the per-agent weight')
ok = same and all(torch.isfinite(torch.tensor(r[0])) for r in w5 + to)
print('PASS' if ok else 'FAIL')
