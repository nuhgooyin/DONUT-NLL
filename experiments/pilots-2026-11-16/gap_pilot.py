# Train-versus-validation likelihood of the released model (capacity or overfitting?), and proposer+refiner mixing.
import os, sys, pickle, glob, time
import numpy as np, torch
REPO = os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL'); sys.path.insert(0, REPO)
from torch_geometric.data import HeteroData, Batch
from datamodules import DEFAULT_WAYMO_TRANSFORM
from predictors import DonutNLL
torch.manual_seed(0)
model = DonutNLL.load_from_checkpoint(os.path.join(REPO, 'ckpts/donut-nll/epoch=29-step=228300.ckpt'), map_location='cpu').eval()
split, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
files = sorted(glob.glob(os.path.join(REPO, f'data/waymo/processed/{split}/scenario_*.pkl')))
rec = []; t0 = time.time()
def step_ll(d, gt):
    return torch.logsumexp(torch.log_softmax(d.logits, dim=1) + d.position.log_prob(gt), dim=1)   # [N, T]
for si in range(lo, min(hi, len(files))):
    batch = Batch.from_data_list([DEFAULT_WAYMO_TRANSFORM(HeteroData(pickle.load(open(files[si], 'rb'))))])
    with torch.no_grad():
        out = model(batch)
    a = batch['agent']; gt = a['position'][:, 11:, :2]; val = a['valid_mask'][:, 11:]
    llp, llr = step_ll(out[0][0], gt), step_ll(out[-1][0], gt)
    tg = (a['category'] >= 3) & a['valid_mask'][:, 10]
    for i in torch.where(a['valid_mask'][:, 10])[0].tolist():
        for t in (29, 49, 79):
            if val[i, t]: rec.append((si, i, t, int(a['type'][i]), int(tg[i]), float(llr[i, t]), float(llp[i, t]), float((-llr[i] * val[i]).sum() / val[i].sum().clamp(min=1))))
pickle.dump(rec, open(os.path.join(os.environ['HOME'], f'work/gap_{split}_{lo}_{hi}.pkl'), 'wb'))
print(split, lo, hi, 'records', len(rec), 'in %.0f s' % (time.time() - t0))
