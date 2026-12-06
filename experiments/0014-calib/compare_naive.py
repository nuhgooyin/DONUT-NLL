"""Compare naive outputs (and samples) of two sample files agent by agent."""
import io, pickle, sys, zlib
import numpy as np
def arr(b): return np.load(io.BytesIO(zlib.decompress(b)))
a, b = (pickle.load(open(p, 'rb')) for p in sys.argv[1:3])
assert a.keys() == b.keys(), 'different scenes'
n = diff_pos = diff_pi = 0; mpos = mpi = 0.0; worst = None; dps = []; dpis = []
for s in a:
    for ag in a[s]:
        n += 1
        dp = np.abs(arr(a[s][ag]['naive_pos']) - arr(b[s][ag]['naive_pos'])).max()
        dpi = np.abs(arr(a[s][ag]['naive_pi']) - arr(b[s][ag]['naive_pi'])).max()
        diff_pos += dp > 0; diff_pi += dpi > 0; dps.append(dp); dpis.append(dpi)
        if dp > mpos: mpos, worst = dp, (s, ag)
        mpi = max(mpi, dpi)
print(f'agents {n}; naive_pos differs for {diff_pos} (max {mpos:.3g} m, worst {worst}); naive_pi differs for {diff_pi} (max {mpi:.3g})')
dps, dpis = np.array(dps), np.array(dpis)
print('naive_pos max diff per agent: median %.2g m, p90 %.2g, p99 %.2g; share > 1 cm %.2f%%, > 10 cm %.2f%%, > 1 m %.2f%%' % (
    np.median(dps), np.percentile(dps, 90), np.percentile(dps, 99), 100 * (dps > .01).mean(), 100 * (dps > .1).mean(), 100 * (dps > 1).mean()))
print('naive_pi max diff per agent: median %.2g, p99 %.2g; share > 0.01 %.2f%%, > 0.1 %.2f%%' % (
    np.median(dpis), np.percentile(dpis, 99), 100 * (dpis > .01).mean(), 100 * (dpis > .1).mean()))
