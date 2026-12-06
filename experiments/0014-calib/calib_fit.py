"""0014: fit the sampling calibration by likelihood (never on mAP) from calib_records.py output.

Mean position NLL per record (mixture over modes of the two generalized-Gaussian axes), each record
clipped at 50 as in the 2026-11-16 pilot, minimised over log-parameters with L-BFGS:
  E1:       a mode-weight temperature per horizon (3 parameters)
  E1E2:     per horizon a temperature and along/across-path spread multipliers (9)
  E1E2E3:   the same per agent type: vehicle, pedestrian, cyclist (27)

  python calib_fit.py pilot <records.npz>
      the pilot's procedure on its 286 scenes: one temperature and two multipliers shared over
      horizons (and per horizon / per type), fit on even scene indices, scored on odd ones.
  python calib_fit.py fit <records.npz> <out_prefix> [--boot 100]
      fit each form on the tune half outside the screen quarter (part 2); held-out NLL on the screen
      quarter (part 0) and the report half (parts 1, 3) with bootstrap CIs over scenes; fitted values
      with bootstrap CIs; reliability at 8 s before and after; writes <out_prefix>_<form>.json.
"""
import argparse
import json
import math
import sys

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
STEPS = (29, 49, 79)
TYPES = {1: 'vehicle', 2: 'pedestrian', 3: 'cyclist'}
FORMS = ('E1', 'E1E2', 'E1E2E3')
CLIP = 50.0


def load(path):
    z = np.load(path)
    R = {k: torch.from_numpy(z[k].astype(np.float64)) for k in ('el', 'et', 'sl', 'st', 'pl', 'pt', 'lg')}
    R['h'] = torch.from_numpy(np.searchsorted(STEPS, z['t'].astype(int)))          # horizon 0..2
    R['ty'] = torch.from_numpy(np.array([{1: 0, 2: 1, 3: 2}.get(int(x), 0) for x in z['typ']]))
    R['scene'] = torch.from_numpy(z['scene'].astype(np.int64))
    R['part'] = torch.from_numpy(z['part'].astype(np.int64))
    return R


def lp_axis(e, scale, p, eps=1e-4):
    z = torch.clamp(torch.abs(e) / scale, min=eps)
    return torch.log(p) - math.log(2.0) - torch.log(scale) - torch.lgamma(1.0 / p) - z ** p


def record_nll(R, m, logT, logml, logmt):
    """NLL per record for the records in mask m; logT/logml/logmt are per-record [n] tensors."""
    lw = torch.log_softmax(R['lg'][m] / torch.exp(logT)[:, None], dim=1)
    lp = (lp_axis(R['el'][m], R['sl'][m] * torch.exp(logml)[:, None], R['pl'][m])
          + lp_axis(R['et'][m], R['st'][m] * torch.exp(logmt)[:, None], R['pt'][m]))
    return -torch.logsumexp(lw + lp, dim=1)


def group(R, m, form):
    """Parameter group of each record: horizon, or horizon x type."""
    return R['h'][m] + (3 * R['ty'][m] if form == 'E1E2E3' else 0)


def n_groups(form):
    return 9 if form == 'E1E2E3' else 3


def expand(theta, form, g):
    """theta [G, 3] = (log T, log long, log lat) -> per-record tensors (E1 keeps spreads at 1)."""
    logT = theta[g, 0]
    if form == 'E1':
        z = torch.zeros_like(logT)
        return logT, z, z
    return logT, theta[g, 1], theta[g, 2]


def objective(R, m, form, theta, w=None):
    nll = torch.clamp(record_nll(R, m, *expand(theta, form, group(R, m, form))), max=CLIP)
    return nll.mean() if w is None else (nll * w).sum() / w.sum()


def fit(R, m, form, w=None):
    theta = torch.zeros(n_groups(form), 3, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=1, max_iter=200, tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = objective(R, m, form, theta, w)
        loss.backward()
        return loss
    opt.step(closure)
    return theta.detach()


def values(theta, form):
    """{step: {type or 'all': {T, long, lat}}} from fitted log-parameters."""
    out = {}
    for hi, step in enumerate(STEPS):
        def row(g):
            T, ml, mt = torch.exp(theta[g]).tolist()
            return {'T': T, 'long': 1.0 if form == 'E1' else ml, 'lat': 1.0 if form == 'E1' else mt}
        if form == 'E1E2E3':
            d = {TYPES[k + 1]: row(hi + 3 * k) for k in range(3)}
            d['all'] = d['vehicle']
        else:
            d = {'all': row(hi)}
        out[str(step)] = d
    return out


def scene_boot(R, m, B, rng):
    """B bootstrap weight vectors over the scenes of mask m (weight = times its scene was drawn)."""
    sc = R['scene'][m].numpy()
    u, inv = np.unique(sc, return_inverse=True)
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        yield torch.from_numpy(cnt[inv].astype(np.float64))


def heldout(R, m, form, theta, B, rng):
    base = torch.clamp(record_nll(R, m, *expand(torch.zeros(n_groups(form), 3), form, group(R, m, form))), max=CLIP)
    cal = torch.clamp(record_nll(R, m, *expand(theta, form, group(R, m, form))), max=CLIP)
    d = cal - base
    bs = [float((d * w).sum() / w.sum()) for w in scene_boot(R, m, B, rng)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(base.mean()), float(cal.mean()), float(d.mean()), lo, hi, int(m.sum())


def reliability(R, m, theta, form):
    """8 s: top-mode weight bins against how often the truth is near that mode (2 m along, 1 m across)."""
    m8 = m & (R['h'] == 2)
    g = group(R, m8, form)
    rows = []
    for name, logT in (('before', torch.zeros(int(m8.sum()))), ('after', expand(theta, form, g)[0])):
        w = torch.softmax(R['lg'][m8] / torch.exp(logT)[:, None], dim=1)
        top, k = w.max(1)
        idx = torch.arange(len(k))
        hit = (R['el'][m8][idx, k].abs() < 2.0) & (R['et'][m8][idx, k].abs() < 1.0)
        for lo_, hi_ in ((0, .3), (.3, .5), (.5, .7), (.7, 1.01)):
            s = (top >= lo_) & (top < hi_)
            if s.any():
                rows.append((name, f'{lo_:.1f}-{min(hi_, 1):.1f}', int(s.sum()), float(top[s].mean()), float(hit[s].float().mean())))
    return rows


def cmd_pilot(a):
    R = load(a.records)
    allm = torch.ones(len(R['h']), dtype=torch.bool)
    tr = (R['scene'] % 2 == 0)
    te = ~tr
    rng = np.random.default_rng(0)
    print('records', len(R['h']), 'scenes', int(R['scene'].max()) + 1)

    def shared_fit(m):   # pilot form: one (T, long, lat) shared over horizons and types
        theta = torch.zeros(1, 3, requires_grad=True)
        opt = torch.optim.LBFGS([theta], lr=1, max_iter=200, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            n = int(m.sum())
            loss = torch.clamp(record_nll(R, m, theta[0, 0].expand(n), theta[0, 1].expand(n), theta[0, 2].expand(n)), max=CLIP).mean()
            loss.backward()
            return loss
        opt.step(closure)
        return theta.detach()

    def report(theta, m, name):
        n = int(m.sum())
        base = torch.clamp(record_nll(R, m, *(torch.zeros(n),) * 3), max=CLIP)
        cal = torch.clamp(record_nll(R, m, *(theta[0, i].expand(n) for i in range(3))), max=CLIP)
        d = cal - base
        bs = [float((d * w).sum() / w.sum()) for w in scene_boot(R, m, 3000, rng)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        T, ml, mt = torch.exp(theta[0]).tolist()
        print(f'{name}: spread x{ml:.2f} (along), x{mt:.2f} (across), temperature {T:.2f} | held-out NLL '
              f'{base.mean():.3f} -> {cal.mean():.3f}, diff {d.mean():+.3f} [95% CI {lo:+.3f}, {hi:+.3f}] (n={n})')
    report(shared_fit(tr), te, 'all horizons, even -> odd')
    report(shared_fit(te), tr, 'all horizons, odd -> even')
    for hi_, nm in enumerate(('3 s', '5 s', '8 s')):
        h = R['h'] == hi_
        report(shared_fit(tr & h), te & h, 'horizon ' + nm)
    for k, nm in TYPES.items():
        ty = R['ty'] == k - 1
        if int((tr & ty).sum()) > 100:
            report(shared_fit(tr & ty), te & ty, 'agent type ' + nm)


def cmd_fit(a):
    R = load(a.records)
    fitm = R['part'] == 2
    parts = {'screen quarter': R['part'] == 0, 'report half': R['part'] % 2 == 1}
    print(f'records: fit {int(fitm.sum())} ({len(np.unique(R["scene"][fitm].numpy()))} scenes), '
          + ', '.join(f'{k} {int(v.sum())}' for k, v in parts.items()))
    rng = np.random.default_rng(0)
    summary = {}
    for form in FORMS:
        theta = fit(R, fitm, form)
        vals = values(theta, form)
        boots = [values(fit(R, fitm, form, w), form) for w in scene_boot(R, fitm, a.boot, rng)]
        with open(f'{a.out_prefix}_{form}.json', 'w') as f:
            json.dump(vals, f, indent=1)
        print(f'\n== {form}: fitted values [95% bootstrap CI over scenes, {a.boot} resamples]')
        for step, d in vals.items():
            for ty, r in d.items():
                if form == 'E1E2E3' and ty == 'all':
                    continue
                cis = []
                for p in ('T', 'long', 'lat'):
                    if form == 'E1' and p != 'T':
                        continue
                    lo, hi = np.percentile([b[step][ty][p] for b in boots], [2.5, 97.5])
                    cis.append(f'{p} {r[p]:.3f} [{lo:.3f}, {hi:.3f}]')
                print(f'  step {step} {ty:10s} ' + '  '.join(cis))
        summary[form] = {}
        for name, m in parts.items():
            b, c, d, lo, hi, n = heldout(R, m, form, theta, a.boot_nll, rng)
            summary[form][name] = (b, c, d, lo, hi)
            print(f'  held-out NLL, {name}: {b:.4f} -> {c:.4f}, diff {d:+.4f} [95% CI {lo:+.4f}, {hi:+.4f}] (n={n})')
        print('  reliability at 8 s, report half (top-mode weight bin: n, mean weight, truth near that mode):')
        for name, bin_, n, w, h in reliability(R, parts['report half'], theta, form):
            print(f'    {name:6s} {bin_}: n={n}, weight {w:.2f}, near {100 * h:.0f}%')
    with open(f'{a.out_prefix}_summary.json', 'w') as f:
        json.dump(summary, f, indent=1)


p = argparse.ArgumentParser()
sp = p.add_subparsers(dest='cmd', required=True)
x = sp.add_parser('pilot'); x.add_argument('records')
x = sp.add_parser('fit'); x.add_argument('records'); x.add_argument('out_prefix')
x.add_argument('--boot', type=int, default=100); x.add_argument('--boot_nll', type=int, default=1000)
a = p.parse_args()
{'pilot': cmd_pilot, 'fit': cmd_fit}[a.cmd](a)
