"""A picker that utilizes the answer key, so it has the best possible score for the given predictions. This simply acts
as a ceiling that we can use to compare the performance of our developed pickers.

Usage:
    python oracle_picker.py <pred.pkl> <gt.pkl> <pairs.csv> <out.csv> [checkpoint]

checkpoint can be set to 3s, 5s, 8s, or all (which is the default)
    
For any given pair of agents, there are 36 possible pairwise guesses (since there are 6 guesses per agent). 

The picker first determines which of these 36 guesses are correct at the checkpoint that was chosen. Note that a pairwise
guess is considered correct if each individual guess falls within its own Waymo miss box. Of these correct guesses, the 
one with the highest joint confidence score is ranked first, given a score (joint confidence + 1) higher than any other
guess's score (joint confidence alone is at most 1). Since we need to provide 6 guesses for each pair, to choose the 
remaining guess slots, we simply use the product rule (rank pairwise guesses by joint confidence score, highest to lowest).
Note that if none of the pairwise guesses are correct, we just use the product rule to choose all 6 guesses.

Here's how to use this oracle picker with our grader (joint_grader.py --split report):

    - 3s, 5s, or 8s:  The oracle provides a single correct guess (if one exists) for just this checkpoint, so you should only
                      read this checkpoint's row from the grader. This should give the best possible miss
                      rate and mAP for this checkpoint.

    - all:            The oracle provides up to one correct guess for each checkpoint. Thus, the miss rates should
                      be equal to the "best of 36" from interaction_tests.py. Keep in mind that a pairwise guess 
                      that is considered correct for one checkpoint may not be correct for another checkpoint, so
                      if you use the all option, we don't get the best possible mAP; we only get best possible
                      miss rate.

Finally, note that the output has the same columns as initial_pickers.py: scenario_id, agent_a, agent_b, rank, guess_a, 
guess_b, score

"""
import csv
import sys

import numpy as np

from initial_pickers import read_pairs
from interaction_tests import CHECKPOINTS, hits, load_agents, load_pred
from utils import load_data


def oracle_picks(pa, pia, pb, pib, a, b, checkpoints):
    product = pia[:, None] * pib[None, :]
    by_product = [(f // 6, f % 6) for f in np.argsort(-product.ravel(), kind='stable')]
    chosen = []
    for t in checkpoints:
        if not (a['valid'][t] and b['valid'][t]):
            continue
        right = hits(pa[:, t], a, t)[:, None] & hits(pb[:, t], b, t)[None, :]
        for i, j in by_product:                 # most confident combination that is correct
            if right[i, j]:
                if (i, j) not in chosen:
                    chosen.append((i, j))
                break
    n_oracle = len(chosen)
    for i, j in by_product:                     # fill rest with product picks
        if len(chosen) == 6:
            break
        if (i, j) not in chosen:
            chosen.append((i, j))
    # oracle picks score 1 + product (always above 1); the rest keep product (at most 1)
    return [(i, j, float(product[i, j]) + (1.0 if k < n_oracle else 0.0))
            for k, (i, j) in enumerate(chosen)]


def main():
    if len(sys.argv) not in (5, 6):
        sys.exit(__doc__)
    pred_path, gt_path, pairs_path, out_path = sys.argv[1:5]
    which = sys.argv[5] if len(sys.argv) == 6 else 'all'
    if which == 'all':
        checkpoints = list(CHECKPOINTS.values())
    elif which in CHECKPOINTS:
        checkpoints = [CHECKPOINTS[which]]
    else:
        sys.exit(f'checkpoint must be one of: all, {", ".join(CHECKPOINTS)}')
    pred, gt = load_data(pred_path), load_data(gt_path)
    pairs = read_pairs(pairs_path)
    rows = []
    for sid, scene_pred in pred.items():
        if sid not in gt:
            continue
        agents = load_agents(gt[sid])
        for a_id, b_id in pairs.get(sid, []):
            if a_id not in scene_pred or b_id not in scene_pred:
                continue
            pa, pia = load_pred(scene_pred[a_id])
            pb, pib = load_pred(scene_pred[b_id])
            picks = oracle_picks(pa, pia, pb, pib, agents[a_id], agents[b_id], checkpoints)
            for rank, (i, j, s) in enumerate(picks):
                rows.append({'scenario_id': sid, 'agent_a': a_id, 'agent_b': b_id,
                             'rank': rank, 'guess_a': int(i), 'guess_b': int(j),
                             'score': s})
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['scenario_id', 'agent_a', 'agent_b',
                                          'rank', 'guess_a', 'guess_b', 'score'])
        w.writeheader()
        w.writerows(rows)
    print(f'oracle ({which}): wrote {len(rows)} picks for {len(rows) // 6} pairs to {out_path}')


if __name__ == '__main__':
    main()
