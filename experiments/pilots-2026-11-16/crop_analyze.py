import os, pickle, glob
import numpy as np
from scipy.special import gammaln, logsumexp
W = os.path.join(os.environ['HOME'], 'work')
def load(md):
    rec = []
    for f in sorted(glob.glob(f'{W}/crop{md}_*.pkl')):
        if f.endswith('crop60_0_90.pkl'): continue
        rec += pickle.load(open(f, 'rb'))
    return {(r['si'], r['tid'], r['t']): r for r in rec}
def lp_axis(e, scale, p, eps=1e-4):
    z = np.maximum(np.abs(e) / scale, eps)
    return np.log(p) - np.log(2.0) - np.log(scale) - gammaln(1.0 / p) - z ** p
def stats(r):
    lw = r['lg'] - logsumexp(r['lg'])
    nll = -logsumexp(lw + lp_axis(r['el'], r['sl'], r['pl']) + lp_axis(r['et'], r['st'], r['pt']))
    d = np.sqrt(r['el'] ** 2 + r['et'] ** 2)
    return min(nll, 50.0), d.min(), d[np.argmax(r['lg'])]
A, B = load(30), load(60)
keys = sorted(set(A) & set(B))
print('records 30 m:', len(A), '60 m:', len(B), 'matched:', len(keys), '| polygons per scene: %.0f -> %.0f' % (np.mean([A[k]['npl'] for k in keys]), np.mean([B[k]['npl'] for k in keys])),
      '| agents per scene %.1f -> %.1f' % (np.mean([A[k]['nag'] for k in keys]), np.mean([B[k]['nag'] for k in keys])))
rows = np.array([[k[0], k[2], A[k]['v0'], A[k]['disp'], *stats(A[k]), *stats(B[k])] for k in keys])
rng = np.random.default_rng(0)
def cboot(d, sc, B_=3000):
    u = np.unique(sc); per = np.array([d[sc == s].sum() for s in u]); cnt = np.array([(sc == s).sum() for s in u]); out = []
    for _ in range(B_):
        j = rng.integers(0, len(u), len(u)); out.append(per[j].sum() / cnt[j].sum())
    return np.percentile(out, [2.5, 97.5])
def rep(name, m):
    M = rows[m]
    if len(M) < 20: print(name, 'n =', len(M)); return
    dn, df = M[:, 7] - M[:, 4], M[:, 8] - M[:, 5]
    a, b = cboot(dn, M[:, 0]); c, d = cboot(df, M[:, 0])
    print(f"{name}: n={len(M)} | NLL {M[:,4].mean():.3f} -> {M[:,7].mean():.3f}, diff {dn.mean():+.3f} [{a:+.3f}, {b:+.3f}] | minFDE {M[:,5].mean():.3f} -> {M[:,8].mean():.3f} m, diff {df.mean():+.3f} [{c:+.3f}, {d:+.3f}] | top-mode FDE diff {(M[:,9]-M[:,6]).mean():+.3f}")
t, v0, disp = rows[:, 1], rows[:, 2], rows[:, 3]
rep('all targets, all horizons', np.ones(len(rows), bool))
for tt, nm in [(29, '3 s'), (49, '5 s'), (79, '8 s')]:
    rep('all targets, ' + nm, t == tt)
far = (t == 79) & (disp > 30)
rep('8 s, travelled > 30 m', far)
rep('8 s, travelled > 30 m and slow now (< 5 m/s)', far & (v0 < 5))
rep('8 s, travelled > 30 m and fast now (>= 5 m/s)', far & (v0 >= 5))
rep('8 s, travelled <= 30 m', (t == 79) & (disp <= 30))
rep('5 s, travelled > 30 m', (t == 49) & (disp > 30))
