# Pilot: does RoadAttention's per-polygon cap of 100 agent tokens (kept in index order by the CUDA kernel)
# hurt the released model? Same checkpoint, same scenes, two edge rules: GPU-faithful cap vs no cap.
import os, sys, pickle, glob, time
import numpy as np, torch
REPO = os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL'); sys.path.insert(0, REPO)
from torch_geometric.data import HeteroData, Batch
from utils.cluster import radius
from datamodules import DEFAULT_WAYMO_TRANSFORM
from predictors import DonutNLL
import layers.donut_attentions as DA
from utils import angle_between_2d_vectors, wrap_angle

CAP = {'v': 100}

def create_edges(pl_pos, pl_head, pl_batch, dst_pos, dst_head, dst_mask, dst_batch, radius_r2a, max_degree=100):
    num_modes, num_steps = dst_pos.shape[1], dst_pos.shape[2]
    dst_batch = dst_batch[:, None].repeat(1, num_modes * num_steps).reshape(-1)
    dst_pos = dst_pos.reshape(-1, 2); dst_mask = dst_mask.reshape(-1); dst_head = dst_head.reshape(-1)
    dst_head_vec = torch.stack([dst_head.cos(), dst_head.sin()], dim=-1)
    e = radius(x=dst_pos, y=pl_pos, r=radius_r2a, batch_x=dst_batch, batch_y=pl_batch,
               max_num_neighbors=(CAP['v'] or 10**7))   # utils.cluster keeps the first hits per polygon in index order, like the CUDA kernel
    e = e[:, dst_mask[e[1]]]
    rel_pos = pl_pos[e[0]] - dst_pos[e[1]]
    dist = torch.linalg.norm(rel_pos, dim=-1)
    direction = angle_between_2d_vectors(ctr_vector=dst_head_vec[e[1]], nbr_vector=rel_pos)
    rel_head = wrap_angle(pl_head[e[0]] - dst_head[e[1]])
    return e, torch.stack([dist, direction, rel_head], dim=-1)

DA.RoadAttention.create_edges = staticmethod(create_edges)
torch.manual_seed(0)
model = DonutNLL.load_from_checkpoint(os.path.join(REPO, 'ckpts/donut-nll/epoch=29-step=228300.ckpt'), map_location='cpu').eval()
files = sorted(glob.glob(os.path.join(REPO, 'data/waymo/processed/val/scenario_*.pkl')))
sel = pickle.load(open(os.path.join(os.environ['HOME'], 'work/cap_sel.pkl'), 'rb'))
lo, hi = int(sys.argv[1]), int(sys.argv[2])
out = []; t0 = time.time()
for si in sel[lo:hi]:
    raw = pickle.load(open(files[si], 'rb'))
    res = {}
    for name, cap in [('cap', 100), ('nocap', None)]:
        CAP['v'] = cap
        batch = Batch.from_data_list([DEFAULT_WAYMO_TRANSFORM(HeteroData(pickle.loads(pickle.dumps(raw))))])
        with torch.no_grad():
            pred = model(batch)[-1][0]
        a = batch['agent']
        gt = a['position'][:, 11:, :2]; val = a['valid_mask'][:, 11:]
        lp = pred.position.log_prob(gt)                                   # [N, K, T]
        ll = torch.logsumexp(torch.log_softmax(pred.logits, dim=1) + lp, dim=1)   # [N, T] step log-lik (position)
        mean = pred.position_mean                                          # [N, K, T, 2]
        fde = torch.linalg.norm(mean - gt[:, None], dim=-1)               # [N, K, T]
        top = pred.pi.argmax(1)                                            # [N, T]
        res[name] = dict(ll=ll.numpy(), val=val.numpy(), minfde=fde.min(1)[0].numpy(),
                         topfde=torch.gather(fde, 1, top[:, None]).squeeze(1).numpy(),
                         tgt=(a['category'] >= 3).numpy(), pos0=a['position'][:, 10, :2].numpy(), v0=a['valid_mask'][:, 10].numpy())
    out.append((si, res))
    print(si, 'N', len(res['cap']['tgt']), 'ntgt', int(res['cap']['tgt'].sum()), 'max|dll|', float(np.abs(res['cap']['ll'] - res['nocap']['ll']).max()), flush=True)
pickle.dump(out, open(os.path.join(os.environ['HOME'], f'work/pilot_{lo}_{hi}.pkl'), 'wb'))
print('done %d scenes in %.0f s' % (len(out), time.time() - t0))
