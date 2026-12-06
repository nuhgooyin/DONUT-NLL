# Calibration pilot: store, for each target and horizon (3, 5, 8 s), the released model's mixture parameters
# and the truth's error in each mode's frame, so spread multipliers / a logit temperature can be fitted offline.
import os, sys, pickle, glob, time
import numpy as np, torch
REPO = os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL'); sys.path.insert(0, REPO)
from torch_geometric.data import HeteroData, Batch
from datamodules import DEFAULT_WAYMO_TRANSFORM as _T
from torch_geometric.transforms import Compose
from transforms import RemoveDistantPolygons
MD = int(sys.argv[3])
DEFAULT_WAYMO_TRANSFORM = Compose([RemoveDistantPolygons(max_dist=MD, t_hist=11, t_pred=80) if isinstance(t, RemoveDistantPolygons) else t for t in _T.transforms])
from predictors import DonutNLL
torch.manual_seed(0)
model = DonutNLL.load_from_checkpoint(os.path.join(REPO, 'ckpts/donut-nll/epoch=29-step=228300.ckpt'), map_location='cpu').eval()
files = sorted(glob.glob(os.path.join(REPO, 'data/waymo/processed/val/scenario_*.pkl')))
lo, hi = int(sys.argv[1]), int(sys.argv[2]); S = [29, 49, 79]
rec = []; t0 = time.time()
for si in range(lo, min(hi, len(files))):
    batch = Batch.from_data_list([DEFAULT_WAYMO_TRANSFORM(HeteroData(pickle.load(open(files[si], 'rb'))))])
    with torch.no_grad():
        pred = model(batch)[-1][0]
    a = batch['agent']; P = pred.position
    ids = [str(x) for xs in a['id'] for x in xs]
    npl = int(batch['map_polygon']['num_nodes'])
    gt = a['position'][:, 11:, :2]; val = a['valid_mask'][:, 11:]
    r = gt.unsqueeze(1) - P.loc
    c, s = torch.cos(P.heading), torch.sin(P.heading)
    el = r[..., 0] * c + r[..., 1] * s; et = -r[..., 0] * s + r[..., 1] * c
    for i in torch.where((a['category'] >= 3) & a['valid_mask'][:, 10])[0].tolist():
        for t in S:
            if not val[i, t]: continue
            rec.append(dict(si=si, i=i, tid=ids[i], npl=npl, nag=len(ids), v0=float(torch.linalg.norm(a['position'][i, 10, :2] - a['position'][i, 9, :2]) * 10), disp=float(torch.linalg.norm(gt[i, t] - a['position'][i, 10, :2])), t=t, typ=int(a['type'][i]), el=el[i, :, t].numpy(), et=et[i, :, t].numpy(),
                            sl=P.long_axis.scale[i, :, t].numpy(), st=P.lat_axis.scale[i, :, t].numpy(),
                            pl=P.long_axis.shape[i, :, t].numpy(), pt=P.lat_axis.shape[i, :, t].numpy(),
                            lg=pred.logits[i, :, t].numpy()))
pickle.dump(rec, open(os.path.join(os.environ['HOME'], f'work/crop{MD}_{lo}_{hi}.pkl'), 'wb'))
print('scenes', lo, hi, 'records', len(rec), 'in %.0f s' % (time.time() - t0))
