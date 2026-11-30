"""Train the learned pair picker and write its picks for the report half.

Usage:
    python train_picker.py <pair_features.csv.gz> <out_folder> [options]

    python train_picker.py pair_features.csv.gz results                     # LR + GBT + rank, label = hit at 8 s
    python train_picker.py pair_features.csv.gz results --drop distance     # ablation
    python train_picker.py pair_features.csv.gz results --label 3           # train for 3 s instead

Options:
    --models lr gbt rank    which models to train (default: all three)
    --drop GROUP ...    leave out feature groups: confidence, distance, ahead, agents
    --label 3|5|8       which time's hit to learn (default 8)
    --cs 0.01 0.1 1     values of C to try for logistic regression (used by lr and rank)

Models:
    lr      logistic regression on single candidates ("is this candidate correct?")
    gbt     boosted trees on single candidates
    rank    pairwise ranking: logistic regression trained on (correct, wrong) candidates of the same pair,
            so it only learns how to order the 36 candidates within a pair. Its score is squashed to 0-1,
            but it isn't a calibrated probability.

On top of the columns from build_pair_features.py, this script adds features that compare each candidate
with the other 35 of its pair: log confidences (log_conf_a/b, log_product), the candidate's rank by product
(product_rank), each guess's confidence as a share of that agent's top confidence (share_a/b), and the
distance compared with the pair's closest candidate (d_rel3/5/8, d_rank3/5/8).

Here are the steps that are taken:

    1. Train on the tune half only (just the rows where the label time can be scored).
    2. Choose settings with 5-fold cross-validation inside the tune half, grouped by pair. This makes it so that
       all the rows of a pair are in the same fold. The score used is the miss rate of the top 6 at the label
       time. The standard rule's miss rate on the same folds is printed next to it for comparison.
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
    'confidence': ['conf_a', 'conf_b', 'product', 'rank_a', 'rank_b',
                   'log_conf_a', 'log_conf_b', 'log_product', 'product_rank', 'share_a', 'share_b'],
    'distance': ['d3', 'd5', 'd8', 'd_min', 'close',
                 'd_rel3', 'd_rel5', 'd_rel8', 'd_rank3', 'd_rank5', 'd_rank8'],
    'ahead': ['ahead3', 'side3', 'ahead5', 'side5', 'ahead8', 'side8'],
    'agents': ['ped_a', 'cyc_a', 'ped_b', 'cyc_b', 'speed_a', 'speed_b', 'cur_dist', 'head_diff'],
}
SEED = 0
PAIRS_PER_COMPARISON = 30   # ranking model: (correct, wrong) comparisons sampled per Waymo pair


def load(path):
    df = pd.read_csv(path, dtype={'scenario_id': str, 'agent_a': str, 'agent_b': str})
    # one id per Waymo pair, and agent types as yes/no columns (vehicle = both 0)
    df['pair'] = df.groupby(['scenario_id', 'agent_a', 'agent_b'], sort=False).ngroup()
    for who in ('a', 'b'):
        df[f'ped_{who}'] = (df[f'type_{who}'] == 2).astype(int)
        df[f'cyc_{who}'] = (df[f'type_{who}'] == 3).astype(int)
    add_within_pair_features(df)
    return df


def add_within_pair_features(df):
    """Features that compare a candidate with the other 35 candidates of the same pair."""
    g = df.groupby('pair')
    df['log_conf_a'] = np.log(df['conf_a'] + 1e-6)
    df['log_conf_b'] = np.log(df['conf_b'] + 1e-6)
    df['log_product'] = df['log_conf_a'] + df['log_conf_b']                  # the standard rule's score, on a log scale
    df['product_rank'] = g['product'].rank(ascending=False, method='first') - 1  # 0 = the standard rule's first pick
    df['share_a'] = df['conf_a'] / g['conf_a'].transform('max').clip(lower=1e-6)  # 1 = this agent's most confident guess
    df['share_b'] = df['conf_b'] / g['conf_b'].transform('max').clip(lower=1e-6)
    for t in TIMES:
        df[f'd_rel{t}'] = df[f'd{t}'] - g[f'd{t}'].transform('min')            # metres more than the pair's closest candidate
        df[f'd_rank{t}'] = g[f'd{t}'].rank(method='first') - 1                 # 0 = closest candidate of the pair


class Scorer:
    """Wraps the three model kinds behind one fit / score interface."""

    def __init__(self, kind, c=1.0):
        self.kind, self.c = kind, c

    def fit(self, x, y, pairs):
        if self.kind == 'lr':
            self.model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                       LogisticRegression(C=self.c, max_iter=2000)).fit(x, y)
        elif self.kind == 'gbt':
            self.model = HistGradientBoostingClassifier(random_state=SEED).fit(x, y)
        else:
            self._fit_ranker(x, y, pairs)
        return self

    def _fit_ranker(self, x, y, pairs):
        """Pairwise ranking: learn w so that w . (correct - wrong) > 0 for candidates of the SAME pair.

        Anything that is the same for all 36 candidates of a pair cancels out, so the model
        can only learn how to order candidates within a pair, which is exactly what picking needs.
        """
        self.prep = make_pipeline(SimpleImputer(strategy='median'), StandardScaler()).fit(x)
        z = self.prep.transform(x)
        y, pairs = np.asarray(y), np.asarray(pairs)
        rng = np.random.default_rng(SEED)
        order = np.argsort(pairs, kind='stable')
        starts = np.flatnonzero(np.r_[True, pairs[order][1:] != pairs[order][:-1]])
        diffs = []
        for rows in np.split(order, starts[1:]):
            pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
            if len(pos) == 0 or len(neg) == 0:
                continue
            k = min(PAIRS_PER_COMPARISON, len(pos) * len(neg))
            diffs.append(z[rng.choice(pos, k)] - z[rng.choice(neg, k)])
        d = np.vstack(diffs)
        self.model = LogisticRegression(C=self.c, max_iter=2000, fit_intercept=False).fit(
            np.vstack([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))])

    def score(self, x):
        if self.kind == 'rank':
            return 1 / (1 + np.exp(-self.prep.transform(x) @ self.model.coef_[0]))
        return self.model.predict_proba(x)[:, 1]

    def weights(self, features):
        coef = self.model[-1].coef_[0] if self.kind == 'lr' else self.model.coef_[0]
        return pd.Series(coef, index=features).sort_values(key=abs, ascending=False)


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
    """Mean miss rate of the top 6 at the label time over 5 folds (grouped by pair),
    for the model and, on the same folds, for the standard rule."""
    model_scores, rule_scores = [], []
    for fit_idx, val_idx in GroupKFold(n_splits=5).split(tune, groups=tune['pair']):
        fit, val = tune.iloc[fit_idx], tune.iloc[val_idx]
        fit = fit[fit[f'valid{label}'] == 1]
        scorer = Scorer(kind, c).fit(fit[features], fit[f'hit{label}'], fit['pair'])
        model_scores.append(miss_rate(val, top6_index(val, scorer.score(val[features])), label))
        rule_scores.append(miss_rate(val, top6_index(val, val['product'].to_numpy()), label))
    return float(np.mean(model_scores)), float(np.mean(rule_scores))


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
    ap.add_argument('--models', nargs='+', default=['lr', 'gbt', 'rank'], choices=['lr', 'gbt', 'rank'])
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
        if kind in ('lr', 'rank'):
            cv = {c: cross_validate(tune, features, args.label, kind, c) for c in args.cs}
            for c, (m, r) in cv.items():
                say(f'  C = {c:<6g} cross-validated {args.label} s miss rate = {m:.4f}   (standard rule on the same folds: {r:.4f})')
            best_c = min(cv, key=lambda c: cv[c][0])
            say(f'  chosen C = {best_c:g}')
        else:
            best_c = 1.0
            m, r = cross_validate(tune, features, args.label, kind, best_c)
            say(f'  default settings: cross-validated {args.label} s miss rate = {m:.4f}   (standard rule on the same folds: {r:.4f})')

        scorer = Scorer(kind, best_c).fit(train[features], train[f'hit{args.label}'], train['pair'])
        prob = scorer.score(report[features])
        path = os.path.join(args.out_folder, f'picks_{kind}_{tag}.csv')
        picked[kind] = write_picks(report, prob, path)
        say(f'  wrote {path}')
        if kind in ('lr', 'rank'):  # which features push the score up or down (scaled units)
            say(f'  biggest {kind} weights: '
                + ', '.join(f'{k} {v:+.2f}' for k, v in scorer.weights(features).head(8).items()))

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
