# How often does RoadAttention's max_degree=100 cap (per polygon, counted in agent tokens, 6 per agent
# during decoding) cut agents off from nearby map polygons? Counted at the current step on processed val.
import os, sys, pickle, glob, time
import numpy as np, torch
REPO = os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL'); sys.path.insert(0, REPO)
from torch_geometric.data import HeteroData
from datamodules import DEFAULT_WAYMO_TRANSFORM
files = sorted(glob.glob(os.path.join(REPO, 'data/waymo/processed/val/scenario_*.pkl')))
lo, hi = int(sys.argv[1]), int(sys.argv[2])
R, CAP, MODES = 50.0, 100, 6
keep_agents = CAP // MODES                      # 16 agents fully kept per polygon
rows = []; t0 = time.time()
for fn in files[lo:hi]:
    data = DEFAULT_WAYMO_TRANSFORM(HeteroData(pickle.load(open(fn, 'rb'))))
    a = data['agent']
    pos = a['position'][:, 10, :2].numpy(); valid = a['valid_mask'][:, 10].numpy().astype(bool)
    tgt = (a['category'].numpy() >= 3) & valid
    pl = data['map_polygon']['position'][:, :2].numpy()
    N, P = len(pos), len(pl)
    d = np.linalg.norm(pl[:, None, :] - pos[None, :, :], axis=-1) <= R          # [P, N] in radius
    rank = np.cumsum(d, axis=1) - 1                                               # index-order rank among matches
    lost = d & (rank >= keep_agents)                                              # agent fully cut from this polygon
    n_in = d.sum(0); n_lost = lost.sum(0)
    crowded = int((d.sum(1) > keep_agents).sum())
    rows.append(dict(N=int(N), nvalid=int(valid.sum()), P=int(P), crowded_pl=crowded, ntgt=int(tgt.sum()),
                     tgt_any=int(((n_lost > 0) & tgt).sum()), tgt_half=int(((n_lost > 0.5 * np.maximum(n_in, 1)) & tgt).sum()),
                     tgt_frac=float((n_lost[tgt] / np.maximum(n_in[tgt], 1)).sum()),
                     val_any=int(((n_lost > 0) & valid).sum()), val_half=int(((n_lost > 0.5 * np.maximum(n_in, 1)) & valid).sum()),
                     invalid_in=int((d[:, ~valid].sum())), all_in=int(d.sum()), tgt_idx_mean=float(np.where(tgt)[0].mean()) if tgt.any() else -1))
pickle.dump(rows, open(os.path.join(os.environ['HOME'], f'work/cap_{lo}_{hi}.pkl'), 'wb'))
print(len(rows), 'scenes in %.0f s' % (time.time() - t0))
