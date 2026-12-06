# How often does a traffic-light state change within the 1.1 s of history? Raw validation shard 0 (286 scenes). No model.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from womd import scenarios
REPO = os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL')
path = os.path.join(REPO, 'data/waymo/raw/validation/validation.tfrecord-00000-of-00150')
n = with_lights = changed = 0; lanes_tot = lanes_changed = 0
for s in scenarios(path):
    n += 1
    hist = {}
    for t, dms in enumerate(s.dynamic_map_states[:11]):
        for ls in dms.lane_states:
            hist.setdefault(ls.lane, {})[t] = ls.state
    cur = {l for l, d in hist.items() if 10 in d}
    if not cur: continue
    with_lights += 1
    ch = 0
    for l in cur:
        st = [hist[l][t] for t in sorted(hist[l])]
        lanes_tot += 1
        if len(set(st)) > 1: ch += 1
    lanes_changed += ch
    if ch: changed += 1
print('scenes', n, 'with lights at current step', with_lights, 'with a state change in history', changed, '= %.1f%%' % (100 * changed / max(with_lights, 1)))
print('controlled lanes', lanes_tot, 'changed', lanes_changed, '= %.1f%%' % (100 * lanes_changed / max(lanes_tot, 1)))
