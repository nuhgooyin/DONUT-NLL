"""Records where each agent of every pair is at the final seen moment.

Usage (run in the project environment, which has torch, because the scene files
contain torch tensors):
    python pair_states.py <processed validation folder> <waymo_pairs.csv> <pair_states.csv>

    e.g. python pair_states.py ~/scratch/DONUT-NLL/data/waymo/processed/val waymo_pairs.csv pair_states.csv

Keep in mind that each scene in the dataset spans 9.1 seconds, recorded 10 times each second. Thus, each scene
is made up of 91 moments, which are numbered from 0 to 90, corresponding to their time index. The prediction
task at hand has the model seeing the first 11 moments (1.1 seconds) of the scene, and then predicting where the
agents go over the remaining 80 moments (8 seconds). Note that Waymo scores predictions every 0.5 seconds.

For each pair in waymo_pairs.csv (which we obtain by running count_interesting.py), this script opens scenario_<id>.pkl
and reads the following attributes for each agent in the pair at time index 10:

    - x, y        position (in the same coordinate system as the predictions and the answer key)
    - heading     direction the agent faces (in radians)
    - vx, vy      velocity (in m/s)
    - valid       whether the agent was actually observed at that moment (1 if yes, 0 if no)

Please note that the "current position" in interaction_tests.py is not used since this value is estimated from an agent's
position 0.5 s into the future. Thus, if we implemented a feature based on this value, we'd have data leakage. As such,
we only read moment 10.
"""
import csv
import os
import pickle
import sys

CURRENT = 10  # last history step; never read anything after this


def to_list(x):
    """Turn a torch tensor or numpy array into a plain Python list."""
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return x.tolist()


def main(folder, pairs_csv, out_csv):
    with open(pairs_csv) as f:
        pairs = list(csv.DictReader(f))

    fields = ['scenario_id', 'agent_a', 'agent_b']
    for who in ('a', 'b'):
        fields += [f'{who}_x', f'{who}_y', f'{who}_heading', f'{who}_vx', f'{who}_vy', f'{who}_valid']

    written, no_file, no_agent = 0, 0, 0
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k, p in enumerate(pairs):
            path = os.path.join(folder, f"scenario_{p['scenario_id']}.pkl")
            if not os.path.exists(path):
                no_file += 1
                continue
            with open(path, 'rb') as g:
                agent = pickle.load(g)['agent']
            ids = [str(i) for i in agent['id']]
            if p['agent_a'] not in ids or p['agent_b'] not in ids:
                no_agent += 1
                continue

            row = {'scenario_id': p['scenario_id'], 'agent_a': p['agent_a'], 'agent_b': p['agent_b']}
            for who, aid in (('a', p['agent_a']), ('b', p['agent_b'])):
                i = ids.index(aid)
                pos = to_list(agent['position'][i, CURRENT])    # [x, y, (z)]
                vel = to_list(agent['velocity'][i, CURRENT])    # [vx, vy, (vz)]
                row[f'{who}_x'], row[f'{who}_y'] = pos[0], pos[1]
                row[f'{who}_heading'] = float(to_list(agent['heading'][i, CURRENT]))
                row[f'{who}_vx'], row[f'{who}_vy'] = vel[0], vel[1]
                row[f'{who}_valid'] = int(bool(to_list(agent['valid_mask'][i, CURRENT])))
            w.writerow(row)
            written += 1
            if (k + 1) % 2000 == 0:
                print(f'  ...{k + 1} of {len(pairs)} pairs', flush=True)

    print(f'Pairs in {pairs_csv}: {len(pairs)}')
    print(f'Written: {written}   scene file missing: {no_file}   agent id not found: {no_agent}')
    print(f'Saved to {out_csv}')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
