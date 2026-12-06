import os, pickle
import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.optimize import minimize
rec = []
for f in ['calib_0_110.pkl', 'calib_110_286.pkl']:
    rec += pickle.load(open(os.path.join(os.environ['HOME'], 'work', f), 'rb'))
A = {k: np.array([r[k] for r in rec], dtype=float) for k in ['el', 'et', 'sl', 'st', 'pl', 'pt', 'lg']}
si = np.array([r['si'] for r in rec]); t = np.array([r['t'] for r in rec]); typ = np.array([r['typ'] for r in rec])
def lp_axis(e, scale, p, eps=1e-4):
    z = np.maximum(np.abs(e) / scale, eps)
    return np.log(p) - np.log(2.0) - np.log(scale) - gammaln(1.0 / p) - z ** p
def nll(theta, m):
    ml, mt, T = np.exp(theta)
    lw = A['lg'][m] / T; lw = lw - logsumexp(lw, axis=1, keepdims=True)
    lp = lp_axis(A['el'][m], A['sl'][m] * ml, A['pl'][m]) + lp_axis(A['et'][m], A['st'][m] * mt, A['pt'][m])
    return -logsumexp(lw + lp, axis=1)
clip = lambda x: np.minimum(x, 50.0)
tr = si % 2 == 0; te = ~tr
print('records', len(rec), 'targets', len({(r['si'], r['i']) for r in rec}), 'scenes', len(set(si)), '| by type', {int(k): int((typ == k).sum()) for k in np.unique(typ)})
base = nll(np.zeros(3), np.ones(len(rec), bool))
print('uncalibrated position NLL: mean(clipped at 50) %.3f, median %.3f, share over 50: %.1f%%' % (clip(base).mean(), np.median(base), 100 * (base > 50).mean()))
def fit(mask):
    return minimize(lambda th: clip(nll(th, mask)).mean(), np.zeros(3), method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-5, maxiter=2000)).x
rng = np.random.default_rng(0)
def heldout(th, mask, name):
    b = nll(np.zeros(3), mask); c = nll(th, mask); d = clip(c) - clip(b)
    sc = si[mask]; u = np.unique(sc); per = np.array([d[sc == s].sum() for s in u]); cnt = np.array([(sc == s).sum() for s in u])
    bs = []
    for _ in range(3000):
        j = rng.integers(0, len(u), len(u)); bs.append(per[j].sum() / cnt[j].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print('%s: spread x%.2f (along path), x%.2f (across), weight temperature %.2f | held-out NLL %.3f -> %.3f, diff %+.3f [95%% CI %+.3f, %+.3f] (n=%d), median %.3f -> %.3f' % (
        name, np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), clip(b).mean(), clip(c).mean(), d.mean(), lo, hi, mask.sum(), np.median(b), np.median(c)))
th = fit(tr); heldout(th, te, 'all horizons, fit on even scenes -> odd scenes')
th2 = fit(te); heldout(th2, tr, 'all horizons, fit on odd scenes -> even scenes')
for tt, nm in [(29, '3 s'), (49, '5 s'), (79, '8 s')]:
    heldout(fit(tr & (t == tt)), te & (t == tt), 'horizon ' + nm)
for k in np.unique(typ):
    if (tr & (typ == k)).sum() > 100: heldout(fit(tr & (typ == k)), te & (typ == k), 'agent type %d' % k)
# is the top-weight mode right as often as its weight says? (hit = truth within 2 m along and 1 m across of that mode at 8 s)
m8 = t == 79; lw = A['lg'][m8]; w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True)); k = w.argmax(1); idx = np.arange(m8.sum())
hit = (np.abs(A['el'][m8][idx, k]) < 2.0) & (np.abs(A['et'][m8][idx, k]) < 1.0)
for lo_, hi_ in [(0, .3), (.3, .5), (.5, .7), (.7, 1.01)]:
    s = (w[idx, k] >= lo_) & (w[idx, k] < hi_)
    if s.sum(): print('top-mode weight %.1f-%.1f: n=%d, mean weight %.2f, truth near that mode %.0f%%' % (lo_, hi_, s.sum(), w[idx, k][s].mean(), 100 * hit[s].mean()))
