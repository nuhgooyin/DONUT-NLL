"""Train the learned pair picker and write its picks for the report half.

Usage:
    python train_picker.py <pair_features.csv.gz> <out_folder> [options]

    python train_picker.py pair_features.csv.gz results                     # LR + GBT, label = hit at 8 s
    python train_picker.py pair_features.csv.gz results --drop distance     # ablation
    python train_picker.py pair_features.csv.gz results --label 3           # train for 3 s instead

Options:
    --models lr gbt     which models to train (default: both)
    --drop GROUP ...    leave out feature groups: confidence, distance, ahead, agents
    --label 3|5|8       which time's hit to learn (default 8)
    --cs 0.01 0.1 1     values of C to try for logistic regression

Here are the steps that are taken:

    1. Train on the tune half only (just the rows where the label time can be scored).
    2. Choose settings with 5-fold cross-validation inside the tune half, grouped by pair. This makes it so that
       all the rows of a pair are in the same fold. The score used is the miss rate of the top 6 at the label
       time.
    3. Retrain on the entire tune half. Then, predict a probability for each candidate in the report half. Based
       on this, keep the 6 highest for each pair and write them in the standard picks format: (scenario_id, agent_a,
       agent_b, rank, guess_a, guess_b, score). At this point, we can run joint_grader.py --split report to evaluate
       picker performance.

Note that without using the grader, we do a sanity check using the label columns. That is, it reports the report-half miss 
rates at 3/5/8 s for the standard rule, each model and the best of 36, how much of the gap each model closes, and the miss
rate by pair type at the label time.

Keep in mind that everything is printed and also saved to <out_folder>/summary_<tag>.txt.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TIMES = ['3', '5', '8']
FEATURE_GROUPS = {
    'confidence': ['conf_a', 'conf_b', 'product', 'rank_a', 'rank_b'],
    'distance': ['d3', 'd5', 'd8', 'd_min', 'close'],
    'ahead': ['ahead3', 'side3', 'ahead5', 'side5', 'ahead8', 'side8'],
    'agents': ['ped_a', 'cyc_a', 'ped_b', 'cyc_b', 'speed_a', 'speed_b', 'cur_dist', 'head_diff'],
}
SEED = 0


def load(path):
    df = pd.read_csv(path, dtype={'scenario_id': str, 'agent_a': str, 'agent_b': str})
    # one id per Waymo pair, and agent types as yes/no columns (vehicle = both 0)
    df['pair'] = df.groupby(['scenario_id', 'agent_a', 'agent_b'], sort=False).ngroup()
    for who in ('a', 'b'):
        df[f'ped_{who}'] = (df[f'type_{who}'] == 2).astype(int)
        df[f'cyc_{who}'] = (df[f'type_{who}'] == 3).astype(int)
    return df


def make_model(kind, c=1.0):
    if kind == 'lr':
        # fill any empty values, put features on the same scale, then logistic regression
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(C=c, max_iter=2000))
    return HistGradientBoostingClassifier(random_state=SEED)  # handles empty values itself


def top6_index(part, score):
    """Row labels of the 6 highest-scoring candidates of every pair in `part`."""
    tmp = pd.DataFrame({'pair': part['pair'].to_numpy(), 's': score}, index=part.index)
    return tmp.sort_values(['pair', 's'], ascending=[True, False]).groupby('pair').head(6).index


def miss_rate(part, chosen_index, t):
    """Joint miss rate at time t: share of scoreable pairs with no hit among the chosen rows."""
    valid = part.groupby('pair')[f'valid{t}'].first()
    hit = part.loc[chosen_index].groupby('pair')[f'hit{t}'].max().reindex(valid.index, fill_value=0)
    return float(1 - hit[valid == 1].mean())


def oracle_miss(part, t):
    valid = part.groupby('pair')[f'valid{t}'].first()
    hit = part.groupby('pair')[f'hit{t}'].max()
    return float(1 - hit[valid == 1].mean())


def cross_validate(tune, features, label, kind, c):
    """Mean miss rate of the top 6 at the label time over 5 folds (grouped by pair)."""
    scores = []
    for fit_idx, val_idx in GroupKFold(n_splits=5).split(tune, groups=tune['pair']):
        fit, val = tune.iloc[fit_idx], tune.iloc[val_idx]
        fit = fit[fit[f'valid{label}'] == 1]
        model = make_model(kind, c).fit(fit[features], fit[f'hit{label}'])
        prob = model.predict_proba(val[features])[:, 1]
        scores.append(miss_rate(val, top6_index(val, prob), label))
    return float(np.mean(scores))


def write_picks(report, prob, path):
    idx = top6_index(report, prob)
    picks = report.loc[idx, ['pair', 'scenario_id', 'agent_a', 'agent_b', 'guess_a', 'guess_b']].copy()
    picks['score'] = prob[report.index.get_indexer(idx)]
    picks = picks.sort_values(['pair', 'score'], ascending=[True, False])
    picks['rank'] = picks.groupby('pair').cumcount()
    picks[['scenario_id', 'agent_a', 'agent_b', 'rank', 'guess_a', 'guess_b', 'score']].to_csv(path, index=False)
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('features')
    ap.add_argument('out_folder')
    ap.add_argument('--models', nargs='+', default=['lr', 'gbt'], choices=['lr', 'gbt'])
    ap.add_argument('--drop', nargs='*', default=[], choices=sorted(FEATURE_GROUPS))
    ap.add_argument('--label', default='8', choices=TIMES)
    ap.add_argument('--cs', nargs='+', type=float, default=[0.01, 0.1, 1.0])
    args = ap.parse_args()

    os.makedirs(args.out_folder, exist_ok=True)
    tag = f'label{args.label}' + ''.join(f'_no-{g}' for g in args.drop)
    features = [c for g, cols in FEATURE_GROUPS.items() if g not in args.drop for c in cols]
    lines = []

    def say(text=''):
        print(text, flush=True)
        lines.append(text)

    df = load(args.features)
    tune, report = df[df['half'] == 'tune'], df[df['half'] == 'report']
    train = tune[tune[f'valid{args.label}'] == 1]
    say(f'Run: {tag}   features used: {len(features)}')
    say(f'Tune half: {tune["pair"].nunique()} pairs ({len(train)} rows used for training, '
        f'{train[f"hit{args.label}"].mean():.1%} of them are hits)')
    say(f'Report half: {report["pair"].nunique()} pairs')

    picked = {'standard rule': top6_index(report, report['product'].to_numpy())}
    for kind in args.models:
        say(f'\n[{kind}] choosing settings with 5-fold cross-validation on the tune half...')
        if kind == 'lr':
            cv = {c: cross_validate(tune, features, args.label, 'lr', c) for c in args.cs}
            for c, m in cv.items():
                say(f'  C = {c:<6g} cross-validated {args.label} s miss rate = {m:.4f}')
            best_c = min(cv, key=cv.get)
            say(f'  chosen C = {best_c:g}')
        else:
            best_c = 1.0
            say(f'  default settings: cross-validated {args.label} s miss rate = '
                f'{cross_validate(tune, features, args.label, "gbt", best_c):.4f}')

        model = make_model(kind, best_c).fit(train[features], train[f'hit{args.label}'])
        prob = model.predict_proba(report[features])[:, 1]
        path = os.path.join(args.out_folder, f'picks_{kind}_{tag}.csv')
        picked[kind] = write_picks(report, prob, path)
        say(f'  wrote {path}')

        if kind == 'lr':  # which features push the probability up or down (scaled units)
            coef = pd.Series(model[-1].coef_[0], index=features).sort_values(key=abs, ascending=False)
            say('  biggest logistic-regression weights: '
                + ', '.join(f'{k} {v:+.2f}' for k, v in coef.head(8).items()))

    # ---- quick check on the report half, straight from the labels ----
    say(f'\nReport-half joint miss rate (lower is better):')
    say(f'{"picker":<16}' + ''.join(f'{t + " s":>9}' for t in TIMES))
    best = {t: oracle_miss(report, t) for t in TIMES}
    rates = {name: {t: miss_rate(report, idx, t) for t in TIMES} for name, idx in picked.items()}
    for name, r in rates.items():
        say(f'{name:<16}' + ''.join(f'{r[t]:>9.3f}' for t in TIMES))
    say(f'{"best of 36":<16}' + ''.join(f'{best[t]:>9.3f}' for t in TIMES))

    say('\nShare of the gap (standard rule -> best of 36) closed:')
    for name in args.models:
        closed = [(rates['standard rule'][t] - rates[name][t]) / max(rates['standard rule'][t] - best[t], 1e-9)
                  for t in TIMES]
        say(f'{name:<16}' + ''.join(f'{x:>9.1%}' for x in closed))

    t = args.label
    say(f'\n{t} s miss rate by pair type (report half):')
    say(f'{"pair type":<22}{"pairs":>7}' + ''.join(f'{n:>15}' for n in picked) + f'{"best of 36":>12}')
    for ptype, part in report.groupby('pair_type'):
        n = int(part.groupby('pair')[f'valid{t}'].first().sum())
        if n < 50:
            continue
        cells = ''.join(f'{miss_rate(part, picked[name].intersection(part.index), t):>15.3f}' for name in picked)
        say(f'{ptype:<22}{n:>7}{cells}{oracle_miss(part, t):>12.3f}')

    with open(os.path.join(args.out_folder, f'summary_{tag}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
