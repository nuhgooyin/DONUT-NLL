"""0015 H2: mean target position NLL at 3, 5 and 8 s per checkpoint, from calib_records.py output on the same
first 5,000 validation scenes (deterministic, cap 100). Uses 0014's mixture NLL (records clipped at 50)."""
import math, sys
import numpy as np, torch

torch.set_default_dtype(torch.float64)
CLIP, STEPS = 50.0, (29, 49, 79)


def load(path):   # as 0014's calib_fit.load
    z = np.load(path)
    R = {k: torch.from_numpy(z[k].astype(np.float64)) for k in ('el', 'et', 'sl', 'st', 'pl', 'pt', 'lg')}
    R['h'] = torch.from_numpy(np.searchsorted(STEPS, z['t'].astype(int)))
    R['scene'] = torch.from_numpy(z['scene'].astype(np.int64))
    R['typ'] = torch.from_numpy(z['typ'].astype(np.int64))
    return R


def lp_axis(e, scale, p, eps=1e-4):
    z = torch.clamp(torch.abs(e) / scale, min=eps)
    return torch.log(p) - math.log(2.0) - torch.log(scale) - torch.lgamma(1.0 / p) - z ** p


def target_nll(R):   # mixture position NLL per record, as 0014's record_nll without calibration
    lw = torch.log_softmax(R['lg'], dim=1)
    return -torch.logsumexp(lw + lp_axis(R['el'], R['sl'], R['pl']) + lp_axis(R['et'], R['st'], R['pt']), dim=1)

rows = []
for path in sys.argv[1:]:
    R = load(path)
    n = len(R['h'])
    nll = torch.clamp(target_nll(R), max=CLIP)
    by_h = [float(nll[R['h'] == h].mean()) for h in range(3)]
    scenes = len(np.unique(R['scene'].numpy()))
    by_t = [float(nll[R['typ'] == t].mean()) for t in (1, 2, 3)]
    rows.append((path.split('/')[-1][:-4], by_h, float(nll.mean()), n, scenes, by_t))
print('| checkpoint | NLL 3 s | NLL 5 s | NLL 8 s | mean | vehicle | pedestrian | cyclist | records | scenes |')
print('|---|---|---|---|---|---|---|---|---|---|')
for name, h, m, n, sc, t in rows:
    print(f'| {name} | {h[0]:.4f} | {h[1]:.4f} | {h[2]:.4f} | {m:.4f} | {t[0]:.4f} | {t[1]:.4f} | {t[2]:.4f} | {n} | {sc} |')
