"""Builds the training table for the learned pair picker, with one row per pairwise guess.

Usage:
    python build_pair_features.py <mAP_rectangles.pkl> <gt_val.pkl> <pair_states.csv> <out.csv.gz>

    e.g. python build_pair_features.py samples/tune/full_default/merged/mAP_rectangles.pkl \
             samples/gt_val.pkl pair_states.csv pair_features.csv.gz

Recall that for each Waymo pair (made up of two agents that we can call A and B), there are 36 possible pairwise
guesses (6 guesses per agent). Each of these pairwise guesses has a row in the table we build, with the following
information:

  IDs             scenario_id, agent_a, agent_b, guess_a and guess_b (which of A's and B's guesses, 0-5), pair_type, half

  Features        (stuff known at prediction time only; all distances capped at 100 m)
    - confidence  conf_a, conf_b, product, rank_a, rank_b

    - distance    d3, d5, d8 = metres between A's and B's guessed points at 3/5/8 s.
                  d_min refers to the smallest distance of these 3. close = 1 if
                  d_min < 2 m; otherwise, close = 0.

    - ahead       ahead3/5/8 = how far B's point is in front of A's point, measured
                  along A's current heading (negative = behind). side3/5/8 = how 
                  far it is to A's left (negative = right).

    - agents      type_a, type_b (1 means it's a vehicle, 2 means it's a pedestrian,
                  3 means it's a cyclist). speed_a, speed_b (now), cur_dist (how far
                  apart they are now), head_diff (angle between their current headings,
                  ranging from 0 to pi).

    - motion      how plausible each guess is for its own agent. fwd_a3/5/8 and lat_a3/5/8 = how far A's
                  guessed point is ahead of / to the left of where A is now, measured along A's current
                  heading (negative = behind / right). vratio_a3 and vratio_a8 = the average speed the guess
                  implies (distance from A's current position divided by the time) divided by A's current
                  speed (at least 0.5 m/s), capped at 20. The same for B: fwd_b3/5/8, lat_b3/5/8, vratio_b3/8.

  Labels          (only for training and checking)
    - hit3/5/8    1 if BOTH of the candidate's guesses are inside their own miss box at that time; 0 otherwise
    
    - valid3/5/8  1 if that time can be scored (both true positions exist); 0 otherwise

    
Please note that the distance and ahead features must be computed separately at each time since the window-policy picks 
each time's (3s, 5s, 8s) 6 points separately. For instance, "guess 2 at 3 s" and "guess 2 at 5 s" are unrelated, not on
the same trajectory.

To prevent data leakage, candidate_features does not see the answer key; only candidate_labels sees the answer key.

Finally, we conclude by printing sanity checks that should match the earlier results we got on all pairs. That is, around 80.4 / 
70.5 / 60.5 % kept by the standard rule (top 6 by product) and 91.9 / 86.4 / 81.0 % for the best of 36 at 3 / 5 / 8 s.
"""
import csv
import gzip
import hashlib
import math
import sys
from collections import defaultdict

import numpy as np

from interaction_tests import TYPE_NAMES, hits, load_agents, load_pred
from utils import load_data

TIMES = {'3': 5, '5': 9, '8': 15}   # name -> index among the 16 predicted steps (2 Hz)
CLOSE_M = 2.0                        # guesses closer than this look like a collision
CAP_M = 100.0                        # distances beyond this are capped (far apart = no interaction;
                                     # also guards against empty guesses stored at (0, 0))

ID_COLS = ['scenario_id', 'agent_a', 'agent_b', 'guess_a', 'guess_b', 'pair_type', 'half']
FEATURE_COLS = (['conf_a', 'conf_b', 'product', 'rank_a', 'rank_b']
                + [f'd{t}' for t in TIMES] + ['d_min', 'close']
                + [f'{k}{t}' for t in TIMES for k in ('ahead', 'side')]
                + ['type_a', 'type_b', 'speed_a', 'speed_b', 'cur_dist', 'head_diff']
                + [f'{k}_{w}{t}' for w in ('a', 'b') for k in ('fwd', 'lat') for t in TIMES]
                + [f'vratio_{w}{t}' for w in ('a', 'b') for t in ('3', '8')])
LABEL_COLS = [f'{k}{t}' for t in TIMES for k in ('hit', 'valid')]


def half_of(scenario_id):
    """Same rule as joint_grader.py: even MD5 = tune, odd MD5 = report."""
    return 'tune' if int(hashlib.md5(scenario_id.encode('utf-8')).hexdigest(), 16) % 2 == 0 else 'report'


def read_states(path):
    """{(scenario_id, agent_a, agent_b): {column: float}} from pair_states.py output."""
    states = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row['scenario_id'], row['agent_a'], row['agent_b'])
            states[key] = {k: float(v) for k, v in row.items() if k not in ('scenario_id', 'agent_a', 'agent_b')}
    return states


def pair_type(type_a, type_b):
    """Order-independent label, e.g. 'pedestrian-vehicle' (same as pair_breakdown.py)."""
    return '-'.join(sorted([TYPE_NAMES.get(type_a, 'other'), TYPE_NAMES.get(type_b, 'other')]))


def cap(x):
    """Keep a signed distance within [-CAP_M, CAP_M] (empty values stay empty)."""
    return x if math.isnan(x) else max(-CAP_M, min(CAP_M, x))


def wrap(angle):
    """Angle into [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def own_motion(p, state, who):
    """For each of one agent's 6 guesses: where the guess is relative to where the agent is now
    (ahead / to the left, along its current heading) and the average speed it implies compared
    with the agent's current speed. Returns a list of 6 dicts."""
    nan = float('nan')
    out = [{} for _ in range(6)]
    ok = state is not None and state[f'{who}_valid'] > 0
    if ok:
        x0, y0, h = state[f'{who}_x'], state[f'{who}_y'], state[f'{who}_heading']
        c, s = math.cos(h), math.sin(h)
        speed_now = max(math.hypot(state[f'{who}_vx'], state[f'{who}_vy']), 0.5)
    for g in range(6):
        for name, t in TIMES.items():
            if ok:
                dx, dy = p[g, t, 0] - x0, p[g, t, 1] - y0
                out[g][f'fwd_{who}{name}'] = cap(dx * c + dy * s)
                out[g][f'lat_{who}{name}'] = cap(-dx * s + dy * c)
                if name in ('3', '8'):
                    implied = math.hypot(dx, dy) / float(name)
                    out[g][f'vratio_{who}{name}'] = min(implied / speed_now, 20.0)
            else:
                out[g][f'fwd_{who}{name}'] = out[g][f'lat_{who}{name}'] = nan
                if name in ('3', '8'):
                    out[g][f'vratio_{who}{name}'] = nan
    return out


def candidate_features(pa, pia, pb, pib, state, type_a, type_b):
    """Features for all 36 candidates, in order (i, j) = (0,0), (0,1), ..., (5,5).

    Uses ONLY the predictions (pa, pia, pb, pib), the current state from
    pair_states.csv and the agent types. Never the answer key.
    """
    rank_a = np.argsort(np.argsort(-pia))  # 0 = most confident guess
    rank_b = np.argsort(np.argsort(-pib))

    nan = float('nan')
    ok = state is not None and state['a_valid'] > 0 and state['b_valid'] > 0
    if ok:
        cos_a, sin_a = math.cos(state['a_heading']), math.sin(state['a_heading'])
        agents = {
            'speed_a': math.hypot(state['a_vx'], state['a_vy']),
            'speed_b': math.hypot(state['b_vx'], state['b_vy']),
            'cur_dist': min(math.hypot(state['a_x'] - state['b_x'], state['a_y'] - state['b_y']), CAP_M),
            'head_diff': abs(wrap(state['a_heading'] - state['b_heading'])),
        }
    else:  # no trustworthy current state: leave these empty (the trainer fills them in)
        cos_a = sin_a = nan
        agents = {'speed_a': nan, 'speed_b': nan, 'cur_dist': nan, 'head_diff': nan}

    motion_a, motion_b = own_motion(pa, state, 'a'), own_motion(pb, state, 'b')
    rows = []
    for i in range(6):
        for j in range(6):
            f = {'guess_a': i, 'guess_b': j,
                 'conf_a': pia[i], 'conf_b': pib[j], 'product': pia[i] * pib[j],
                 'rank_a': int(rank_a[i]), 'rank_b': int(rank_b[j])}
            dists = []
            for name, t in TIMES.items():
                vx, vy = pb[j, t] - pa[i, t]          # arrow from A's point to B's point
                d = math.hypot(vx, vy)
                dists.append(d)
                f[f'd{name}'] = min(d, CAP_M)
                f[f'ahead{name}'] = cap(vx * cos_a + vy * sin_a)      # along A's heading
                f[f'side{name}'] = cap(-vx * sin_a + vy * cos_a)      # to A's left
            f['d_min'] = min(min(dists), CAP_M)
            f['close'] = int(min(dists) < CLOSE_M)
            f['type_a'], f['type_b'] = type_a, type_b
            f.update(agents)
            f.update(motion_a[i])
            f.update(motion_b[j])
            rows.append(f)
    return rows


def candidate_labels(pa, pb, a, b):
    """{time: (valid, [6, 6] bool array of hits)} from the answer key."""
    out = {}
    for name, t in TIMES.items():
        valid = bool(a['valid'][t] and b['valid'][t])
        if valid:
            both = hits(pa[:, t], a, t)[:, None] & hits(pb[:, t], b, t)[None, :]
        else:
            both = np.zeros((6, 6), dtype=bool)
        out[name] = (valid, both)
    return out


def fmt(x):
    if isinstance(x, float):
        return 'nan' if math.isnan(x) else f'{x:.4f}'
    return x


def main(pred_path, gt_path, states_path, out_path):
    pred, gt = load_data(pred_path), load_data(gt_path)
    states = read_states(states_path)

    # sanity-check counters
    used = defaultdict(int)       # pairs scoreable at each time
    kept_product = defaultdict(int)
    best_of_36 = defaultdict(int)
    n_pairs, n_rows, no_state, halves = 0, 0, 0, defaultdict(int)

    opener = gzip.open if out_path.endswith('.gz') else open
    with opener(out_path, 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(ID_COLS + FEATURE_COLS + LABEL_COLS)
        for (sid, a_id, b_id) in sorted(states):
            if sid not in pred or sid not in gt:
                continue
            if a_id not in pred[sid] or b_id not in pred[sid]:
                continue
            agents = load_agents(gt[sid])
            if a_id not in agents or b_id not in agents:
                continue
            a, b = agents[a_id], agents[b_id]
            pa, pia = load_pred(pred[sid][a_id])
            pb, pib = load_pred(pred[sid][b_id])

            state = states.get((sid, a_id, b_id))
            if state is None or state['a_valid'] == 0 or state['b_valid'] == 0:
                no_state += 1

            feats = candidate_features(pa, pia, pb, pib, state, a['type'], b['type'])
            labels = candidate_labels(pa, pb, a, b)
            half = half_of(sid)
            ptype = pair_type(a['type'], b['type'])

            for f_ in feats:
                i, j = f_['guess_a'], f_['guess_b']
                lab = {}
                for name, (valid, both) in labels.items():
                    lab[f'hit{name}'] = int(both[i, j])
                    lab[f'valid{name}'] = int(valid)
                w.writerow([sid, a_id, b_id, i, j, ptype, half]
                           + [fmt(f_[c]) for c in FEATURE_COLS]
                           + [lab[c] for c in LABEL_COLS])
            n_rows += len(feats)
            n_pairs += 1
            halves[half] += 1

            # sanity checks: standard rule (top 6 by product) and best of 36
            top6 = np.argsort(-(pia[:, None] * pib[None, :]).ravel())[:6]
            for name, (valid, both) in labels.items():
                if valid:
                    used[name] += 1
                    kept_product[name] += bool(both.ravel()[top6].any())
                    best_of_36[name] += bool(both.any())
            if n_pairs % 2000 == 0:
                print(f'  ...{n_pairs} pairs', flush=True)

    print(f'\nPairs written: {n_pairs}   rows: {n_rows}   (36 per pair: {n_rows == 36 * n_pairs})')
    print(f'Pairs per half: tune {halves["tune"]}, report {halves["report"]}')
    print(f'Pairs without a valid current state (features left empty): {no_state}')
    print('\nSanity check (should be close to 80.4/70.5/60.5 and 91.9/86.4/81.0 % on all pairs):')
    print(f'{"time":<6}{"pairs used":>11}{"standard rule kept":>20}{"best of 36":>12}')
    for name in TIMES:
        n = max(used[name], 1)
        print(f'{name + " s":<6}{used[name]:>11}{kept_product[name] / n:>20.1%}{best_of_36[name] / n:>12.1%}')
    print(f'\nSaved to {out_path}')


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
