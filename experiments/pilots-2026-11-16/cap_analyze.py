import os, sys, pickle, glob
import numpy as np, torch
REPO = os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL'); sys.path.insert(0, REPO)
from torch_geometric.data import HeteroData
from datamodules import DEFAULT_WAYMO_TRANSFORM
files = sorted(glob.glob(os.path.join(REPO, 'data/waymo/processed/val/scenario_*.pkl')))
out = []
for f in ['pilot_0_8.pkl', 'pilot_8_50.pkl', 'pilot_50_89.pkl']:
    out += pickle.load(open(os.path.join(os.environ['HOME'], 'work', f), 'rb'))
rng = np.random.default_rng(0)
rec = []
for si, res in out:
    data = DEFAULT_WAYMO_TRANSFORM(HeteroData(pickle.load(open(files[si], 'rb'))))
    a = data['agent']; pos = a['position'][:, 10, :2].numpy(); pl = data['map_polygon']['position'][:, :2].numpy()
    d = np.linalg.norm(pl[:, None] - pos[None], axis=-1) <= 50.0
    lost = (d & ((np.cumsum(d, 1) - 1) >= 16)).sum(0); nin = d.sum(0)
    c, n = res['cap'], res['nocap']
    assert np.allclose(c['pos0'], pos)
    for i in np.where(c['tgt'] & c['v0'].astype(bool))[0]:
        for s in (29, 49, 79):
            if not c['val'][i, s]: continue
            rec.append((si, i, s, lost[i] / max(nin[i], 1), c['minfde'][i, s], n['minfde'][i, s], c['topfde'][i, s], n['topfde'][i, s], -c['ll'][i, s], -n['ll'][i, s]))
R = np.array(rec, dtype=float)
def boot(x, B=4000):
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return np.percentile(m, [2.5, 97.5])
def report(name, M):
    if len(M) == 0: print(name, 'none'); return
    dm = M[:, 5] - M[:, 4]; dt = M[:, 7] - M[:, 6]; dn = np.clip(M[:, 9], -50, 50) - np.clip(M[:, 8], -50, 50)
    lo, hi = boot(dm); lo2, hi2 = boot(dn); lo3, hi3 = boot(dt)
    print(f"{name}: n={len(M)} (targets x horizons) | minFDE cap {M[:,4].mean():.3f} -> nocap {M[:,5].mean():.3f}, diff {dm.mean():+.3f} m [95% CI {lo:+.3f}, {hi:+.3f}], better {100*(dm<-0.05).mean():.0f}% worse {100*(dm>0.05).mean():.0f}%")
    print(f"    top-mode FDE {M[:,6].mean():.3f} -> {M[:,7].mean():.3f}, diff {dt.mean():+.3f} [{lo3:+.3f}, {hi3:+.3f}] | NLL (clipped +-50) {np.clip(M[:,8],-50,50).mean():.3f} -> {np.clip(M[:,9],-50,50).mean():.3f}, diff {dn.mean():+.3f} [{lo2:+.3f}, {hi2:+.3f}], median diff {np.median(M[:,9]-M[:,8]):+.3f}, better {100*((M[:,9]-M[:,8])<-0.01).mean():.0f}% worse {100*((M[:,9]-M[:,8])>0.01).mean():.0f}%")
print('scenes', len(out), 'records', len(R), 'targets', len({(r[0], r[1]) for r in rec}))
aff = R[R[:, 3] > 0]; heavy = R[R[:, 3] > 0.5]; un = R[R[:, 3] == 0]
report('targets that lose >=1 polygon', aff)
report('  of which lose >50%', heavy)
report('other targets in the same scenes', un)
for s in (29, 49, 79):
    report(f'affected, horizon step {s+1}', aff[aff[:, 2] == s])
# per-target clustering check: mean diff per scene, sign test over scenes
sc = {}
for r in aff: sc.setdefault(r[0], []).append(r[5] - r[4])
m = np.array([np.mean(v) for v in sc.values()])
print('per-scene mean minFDE diff on affected targets: scenes better', int((m < -0.01).sum()), 'worse', int((m > 0.01).sum()), 'of', len(m), '| mean of scene means %+.3f' % m.mean())
