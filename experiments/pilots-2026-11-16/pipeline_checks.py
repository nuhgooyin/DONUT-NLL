# Counts behind several catalogue items: lane anchors (A2), filled-in histories (A5, A6), driveways (A7), removed parked agents (A11).
import os, sys, pickle, glob, copy
import numpy as np, torch
REPO = os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL'); sys.path.insert(0, REPO)
from torch_geometric.data import HeteroData
from datamodules import DEFAULT_WAYMO_TRANSFORM
files = sorted(glob.glob(os.path.join(REPO, 'data/waymo/processed/val/scenario_*.pkl')))
lo, hi = int(sys.argv[1]), int(sys.argv[2])
R = dict(tg=0, tg_hist_incomplete=0, tg_hist_lt3=0, ag=0, ag_hist_incomplete=0, ag_hist_lt3=0, tg_anchor_gt50=0, tg_onlane=0, lane_ext=[],
         drv_pl=0, pl=0, tg_fut=0, tg_fut_near_drv=0, scenes_with_drv=0, ag_before=0, ag_after=0, removed_near_tg=0, removed=0, scenes=0)
for fn in files[lo:hi]:
    raw = pickle.load(open(fn, 'rb'))
    a = raw['agent']; cat = torch.as_tensor(a['category']) > 0
    vm = torch.as_tensor(a['valid_mask']); pos = torch.as_tensor(a['position'])[..., :2]
    cur = vm[:, 10]
    nh = vm[:, :11].sum(1)
    R['tg'] += int((cat & cur).sum()); R['tg_hist_incomplete'] += int((cat & cur & (nh < 11)).sum()); R['tg_hist_lt3'] += int((cat & cur & (nh < 3)).sum())
    R['ag'] += int(cur.sum()); R['ag_hist_incomplete'] += int((cur & (nh < 11)).sum()); R['ag_hist_lt3'] += int((cur & (nh < 3)).sum())
    # driveways (polygon type 5) before RemoveDriveways
    ptype = torch.as_tensor(raw['map_polygon']['type']); ei = torch.as_tensor(raw[('map_point', 'to', 'map_polygon')]['edge_index'])
    mp = torch.as_tensor(raw['map_point']['position'])[:, :2]
    drv = ptype == 5; R['drv_pl'] += int(drv.sum()); R['pl'] += len(ptype); R['scenes_with_drv'] += int(drv.any())
    dpts = mp[drv[ei[1]]]
    for i in torch.where(cat & cur)[0].tolist():
        f = pos[i, 11:][vm[i, 11:]]
        if len(f) == 0: continue
        R['tg_fut'] += 1
        if len(dpts) and float(torch.cdist(f[::5], dpts).min()) < 2.0: R['tg_fut_near_drv'] += 1
    ids_before = [str(x) for x in a['id']]
    data = DEFAULT_WAYMO_TRANSFORM(HeteroData(copy.deepcopy(raw)))
    b = data['agent']; ids_after = set(str(x) for x in b['id'])
    R['ag_before'] += len(ids_before); R['ag_after'] += len(ids_after)
    rem = [i for i, x in enumerate(ids_before) if x not in ids_after and bool(cur[i])]
    R['removed'] += len(rem)
    tg_f = [pos[i, 10:][vm[i, 10:]] for i in torch.where(cat & cur)[0].tolist()]
    tg_f = torch.cat([f[::5] for f in tg_f]) if tg_f else torch.zeros(0, 2)
    for i in rem:
        if len(tg_f) and float(torch.cdist(pos[i, 10][None], tg_f).min()) < 5.0: R['removed_near_tg'] += 1
    # lane anchors after the transform
    mpt = data['map_point']; pl = data['map_polygon']; e = data['map_point', 'to', 'map_polygon'].edge_index
    ctr = mpt['side'] == 2
    lane = (pl['type'] >= 1) & (pl['type'] <= 3)
    cp = mpt['position'][ctr][:, :2]; cpl = e[1][ctr]
    keep = lane[cpl]; cp, cpl = cp[keep], cpl[keep]
    anchor = pl['position'][:, :2]
    if len(cp):
        ext = torch.zeros(len(anchor)); d = torch.linalg.norm(cp - anchor[cpl], dim=-1); ext.scatter_reduce_(0, cpl, d, 'amax')
        R['lane_ext'] += ext[lane].tolist()
        tpos = b['position'][(b['category'] >= 3) & b['valid_mask'][:, 10]][:, 10, :2]
        if len(tpos):
            dd = torch.cdist(tpos, cp); j = dd.argmin(1); on = dd.min(1)[0] < 2.5
            da = torch.linalg.norm(tpos - anchor[cpl[j]], dim=-1)
            R['tg_onlane'] += int(on.sum()); R['tg_anchor_gt50'] += int((on & (da > 50)).sum())
    R['scenes'] += 1
pickle.dump(R, open(os.path.join(os.environ['HOME'], f'work/pipe_{lo}_{hi}.pkl'), 'wb'))
print('ok', R['scenes'])
