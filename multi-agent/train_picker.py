"""Trains the learned picker and writes its picks for the report half.

Usage:
    python train_picker.py <pair_features.csv.gz> <out_folder> [options]

    python train_picker.py pair_features.csv.gz results                     # LR + GBT + rank (+ lgbm), label = hit at 8 s
    python train_picker.py pair_features.csv.gz results --drop distance     # ablation
    python train_picker.py pair_features.csv.gz results --label 3           # train for 3 s instead

Options:
    --models lr gbt rank lgbm    which models to train (default: lr, gbt, rank, plus lgbm if LightGBM is installed)
    --drop GROUP ...    leave out feature groups: confidence, distance, ahead, agents, motion, samemode
    --label 3|5|8       which time's hit to learn (default 8)
    --cs 0.01 0.1 1     values of C to try for logistic regression (used by lr and rank)
    --tune              lgbm tries the settings in LGBM_GRID (tree size, number of trees, learning rate)
                        instead of just the first one; output files get "_tuned" in their name
    --betas 0 0.03 ...  values of beta to try for the "+rule" versions (default: BETAS); output files get
                        "_betas" in their name when this is set

Models:
    lr      logistic regression on single candidates ("is this candidate correct?")
    gbt     boosted trees on single candidates
    rank    pairwise ranking: logistic regression trained on (correct, wrong) candidates of the same pair,
            so it only learns how to order the 36 candidates within a pair. Its score is squashed to 0-1,
            but it isn't a calibrated probability.
    lgbm    LightGBM LambdaRank (only if LightGBM is installed): boosted trees trained to put correct
            candidates near the top of each pair's list, which is what the top 6 needs

Each model is also tried as "<model>+rule": the standard rule's score (log of the product) plus beta times
the model's score, with beta chosen by cross-validation. beta = 0 gives back exactly the standard rule, so
this version can only move away from the rule where that helped on the tune half.

On top of the columns from build_pair_features.py, this script adds features that compare each candidate
with the other 35 of its pair: log confidences (log_conf_a/b, log_product), the candidate's rank by product
(product_rank), each guess's confidence as a share of that agent's top confidence (share_a/b), and the
distance compared with the pair's closest candidate (d_rel3/5/8, d_rank3/5/8).

The samemode group is only used if the table was built with naive.pkl (see build_pair_features.py). With an
older table, those columns are missing, so they're skipped with a note and the results match the older runs.

Here are the steps that are taken:

    1. Train on the tune half only (just the rows where the label time can be scored).
    2. Choose settings with 5-fold cross-validation inside the tune half, grouped by pair. This makes it so that
       all the rows of a pair are in the same fold. The score used is the miss rate of the top 6 at the label
       time. The standard rule's miss rate on the same folds is printed next to it for comparison. For the
       "+rule" versions, beta is chosen the same way.
    3. Retrain on the entire tune half. Then, predict a probability for each candidate in the report half. Based
       on this, keep the 6 highest for each pair and write them in the standard picks format: (scenario_id, agent_a,
       agent_b, rank, guess_a, guess_b, score). At this point, we can run joint_grader.py --split report to evaluate
       picker performance.

Note that without using the grader, we do a sanity check using the label columns. That is, it reports the report-half miss 
rates at 3/5/8 s for the standard rule, each model and the best of 36, how much of the gap each model closes, and the miss
rate by pair type at the label time.

It also prints the training error next to the validation and test error: for each "+rule" picker, the miss rate at
the label time on the tune half it was trained on (training), on the cross-validation folds (cross-val) and on the
report half (report). Finally, it prints how long each step took (loading the table, choosing settings, the final
training and picking the top 6 for the report half), and how many CPUs were available.

Keep in mind that everything is printed and also saved to <out_folder>/summary_<tag>.txt.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRanker
except ImportError:
    LGBMRanker = None


def versions():
    """Library versions, for the timing note."""
    import sklearn
    text = f'scikit-learn {sklearn.__version__}'
    if LGBMRanker is not None:
        import lightgbm
        text += f', LightGBM {lightgbm.__version__}'
    return text


def cpus_available():
    """CPUs this process may use (on Slurm: the ones allocated to the job)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()

TIMES = ['3', '5', '8']
FEATURE_GROUPS = {
    'confidence': ['conf_a', 'conf_b', 'product', 'rank_a', 'rank_b',
                   'log_conf_a', 'log_conf_b', 'log_product', 'product_rank', 'share_a', 'share_b'],
    'distance': ['d3', 'd5', 'd8', 'd_min', 'close',
                 'd_rel3', 'd_rel5', 'd_rel8', 'd_rank3', 'd_rank5', 'd_rank8'],
    'ahead': ['ahead3', 'side3', 'ahead5', 'side5', 'ahead8', 'side8'],
    'agents': ['ped_a', 'cyc_a', 'ped_b', 'cyc_b', 'speed_a', 'speed_b', 'cur_dist', 'head_diff'],
    'motion': [f'{k}_{w}{t}' for w in ('a', 'b') for k in ('fwd', 'lat') for t in TIMES]
              + [f'vratio_{w}{t}' for w in ('a', 'b') for t in ('3', '8')],
    'samemode': [f'{k}{t}' for t in TIMES
                 for k in ('near_a', 'near_b', 'modepi_a', 'modepi_b', 'same', 'same_extra', 'same_prob')],
}
SEED = 0
PAIRS_PER_COMPARISON = 30   # ranking model: (correct, wrong) comparisons sampled per Waymo pair
BETAS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]   # weight of the model's score in the "+rule" versions
LGBM_GRID = [   # settings tried with --tune; the first one is the default
    dict(num_leaves=31, n_estimators=300, learning_rate=0.05, min_child_samples=50),
    dict(num_leaves=15, n_estimators=300, learning_rate=0.05, min_child_samples=50),
    dict(num_leaves=63, n_estimators=300, learning_rate=0.05, min_child_samples=50),
    dict(num_leaves=31, n_estimators=600, learning_rate=0.03, min_child_samples=50),
    dict(num_leaves=31, n_estimators=150, learning_rate=0.10, min_child_samples=50),
    dict(num_leaves=31, n_estimators=300, learning_rate=0.05, min_child_samples=200),
]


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


def runs(pairs):
    """Sizes of consecutive runs of the same pair id (LightGBM's 'group' argument)."""
    change = np.flatnonzero(np.r_[True, pairs[1:] != pairs[:-1], True])
    return np.diff(change)


class Scorer:
    """Wraps the model kinds behind one fit / margin interface (margin: higher = better candidate)."""

    def __init__(self, kind, c=1.0):
        self.kind, self.c = kind, c

    def fit(self, x, y, pairs):
        y, pairs = np.asarray(y), np.asarray(pairs)
        if self.kind == 'lr':
            self.model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                       LogisticRegression(C=self.c, max_iter=2000)).fit(x, y)
        elif self.kind == 'gbt':
            self.model = HistGradientBoostingClassifier(random_state=SEED).fit(x, y)
        elif self.kind == 'lgbm':
            order = np.argsort(pairs, kind='stable')
            settings = self.c if isinstance(self.c, dict) else LGBM_GRID[0]
            self.model = LGBMRanker(objective='lambdarank', lambdarank_truncation_level=12,
                                    random_state=SEED, verbose=-1, **settings)
            self.model.fit(x.iloc[order], y[order], group=runs(pairs[order]))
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

    def margin(self, x):
        if self.kind == 'rank':
            return self.prep.transform(x) @ self.model.coef_[0]
        if self.kind == 'lgbm':
            return self.model.predict(x)
        return self.model.decision_function(x)

    def weights(self, features):
        coef = self.model[-1].coef_[0] if self.kind == 'lr' else self.model.coef_[0]
        return pd.Series(coef, index=features).sort_values(key=abs, ascending=False)


def describe(kind, c):
    """Short text for one setting: C for lr/rank, tree settings for lgbm."""
    if kind in ('lr', 'rank'):
        return f'C = {c:<6g}'
    if kind == 'lgbm' and isinstance(c, dict):
        return (f'leaves={c["num_leaves"]}, trees={c["n_estimators"]}, lr={c["learning_rate"]}, '
                f'min_child={c["min_child_samples"]}')
    return 'default settings'


def rule_score(part):
    """The standard rule's score on a log scale: same order as the product (the tiny constant only keeps log(0) finite)."""
    return np.log(part['product'].to_numpy() + 1e-300)


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -50, 50)))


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


def cross_validate(tune, features, label, kind, c, betas=BETAS):
    """5-fold cross-validation inside the tune half, grouped by pair. Returns the mean miss rate of
    the top 6 at the label time for: the model alone, the standard rule (same folds), and
    rule + beta * model for every beta in BETAS."""
    model_s, rule_s, blend_s = [], [], {b: [] for b in betas}
    for fit_idx, val_idx in GroupKFold(n_splits=5).split(tune, groups=tune['pair']):
        fit, val = tune.iloc[fit_idx], tune.iloc[val_idx]
        fit = fit[fit[f'valid{label}'] == 1]
        m = Scorer(kind, c).fit(fit[features], fit[f'hit{label}'], fit['pair']).margin(val[features])
        rule = rule_score(val)
        model_s.append(miss_rate(val, top6_index(val, m), label))
        rule_s.append(miss_rate(val, top6_index(val, val['product'].to_numpy()), label))
        for b in betas:
            blend_s[b].append(miss_rate(val, top6_index(val, rule + b * m), label))
    return float(np.mean(model_s)), float(np.mean(rule_s)), {b: float(np.mean(v)) for b, v in blend_s.items()}


def write_picks(report, score, path):
    idx = top6_index(report, score)
    picks = report.loc[idx, ['pair', 'scenario_id', 'agent_a', 'agent_b', 'guess_a', 'guess_b']].copy()
    picks['score'] = score[report.index.get_indexer(idx)]
    picks = picks.sort_values(['pair', 'score'], ascending=[True, False])
    picks['rank'] = picks.groupby('pair').cumcount()
    picks[['scenario_id', 'agent_a', 'agent_b', 'rank', 'guess_a', 'guess_b', 'score']].to_csv(path, index=False)
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('features')
    ap.add_argument('out_folder')
    default_models = ['lr', 'gbt', 'rank'] + (['lgbm'] if LGBMRanker is not None else [])
    ap.add_argument('--models', nargs='+', default=default_models, choices=['lr', 'gbt', 'rank', 'lgbm'])
    ap.add_argument('--drop', nargs='*', default=[], choices=sorted(FEATURE_GROUPS))
    ap.add_argument('--label', default='8', choices=TIMES)
    ap.add_argument('--cs', nargs='+', type=float, default=[0.01, 0.1, 1.0])
    ap.add_argument('--tune', action='store_true')
    ap.add_argument('--betas', nargs='+', type=float, default=None)
    args = ap.parse_args()
    betas = args.betas if args.betas is not None else BETAS
    if 'lgbm' in args.models and LGBMRanker is None:
        raise SystemExit('lgbm needs LightGBM: pip install --no-index lightgbm')

    os.makedirs(args.out_folder, exist_ok=True)
    tag = f'label{args.label}' + ''.join(f'_no-{g}' for g in args.drop) + ('_tuned' if args.tune else '') + ('_betas' if args.betas is not None else '')
    features = [c for g, cols in FEATURE_GROUPS.items() if g not in args.drop for c in cols]
    lines = []

    def say(text=''):
        print(text, flush=True)
        lines.append(text)

    start = time.perf_counter()
    df = load(args.features)
    timings = {'load': time.perf_counter() - start}
    missing = [c for c in features if c not in df.columns]
    if missing:  # e.g. a table built before the motion features existed, or without naive.pkl
        features = [c for c in features if c in df.columns]
        say(f'Note: {len(missing)} feature columns are not in this table and were skipped '
            f'(rebuild it with the current build_pair_features.py to use them; samemode also needs naive.pkl)')
    tune, report = df[df['half'] == 'tune'], df[df['half'] == 'report']
    train = tune[tune[f'valid{args.label}'] == 1]
    say(f'Run: {tag}   features used: {len(features)}')
    say(f'Tune half: {tune["pair"].nunique()} pairs ({len(train)} rows used for training, '
        f'{train[f"hit{args.label}"].mean():.1%} of them are hits)')
    say(f'Report half: {report["pair"].nunique()} pairs')

    rule_report = rule_score(report)
    picked = {'standard rule': top6_index(report, report['product'].to_numpy())}
    learned = []
    train_err, cv_err, cv_rule = {}, {}, {}
    for kind in args.models:
        say(f'\n[{kind}] choosing settings with 5-fold cross-validation on the tune half...')
        if kind in ('lr', 'rank'):
            settings = list(args.cs)
        elif kind == 'lgbm':
            settings = LGBM_GRID if args.tune else LGBM_GRID[:1]
        else:
            settings = [1.0]
        cv = {}
        start = time.perf_counter()
        for i, c in enumerate(settings):
            cv[i] = cross_validate(tune, features, args.label, kind, c, betas)
            m, r, blend = cv[i]
            say(f'  {describe(kind, c)} cross-validated {args.label} s miss rate = {m:.4f}   (standard rule on the same folds: {r:.4f})')
            say('      +rule, by beta: ' + ', '.join(f'{b:g}: {v:.4f}' for b, v in blend.items()))
        timings[f'{kind} cv'] = (time.perf_counter() - start, 5 * len(settings))
        i_model = min(cv, key=lambda i: cv[i][0])
        i_blend, beta = min(((i, b) for i in cv for b in betas), key=lambda ib: (cv[ib[0]][2][ib[1]], ib[1]))
        c_model, c_blend = settings[i_model], settings[i_blend]
        if len(settings) > 1:
            say(f'  chosen: model alone [{describe(kind, c_model)}]; {kind}+rule [{describe(kind, c_blend)}], beta = {beta:g}')
        else:
            say(f'  chosen: {kind}+rule beta = {beta:g}')
        say(f'  cross-validated {args.label} s miss rate of the chosen {kind}+rule: {cv[i_blend][2][beta]:.4f}'
            f'   (standard rule: {cv[i_blend][1]:.4f})')
        if beta == 0:
            say('   (beta = 0 means the standard rule itself)')

        start = time.perf_counter()
        scorer = Scorer(kind, c_model).fit(train[features], train[f'hit{args.label}'], train['pair'])
        fit_model = time.perf_counter() - start
        m = scorer.margin(report[features])
        path = os.path.join(args.out_folder, f'picks_{kind}_{tag}.csv')
        picked[kind] = write_picks(report, sigmoid(m), path)
        say(f'  wrote {path}')
        if kind in ('lr', 'rank'):  # which features push the score up or down (scaled units)
            say(f'  biggest {kind} weights: '
                + ', '.join(f'{k} {v:+.2f}' for k, v in scorer.weights(features).head(8).items()))
        blend, fit_blend = scorer, fit_model
        if i_blend != i_model:
            start = time.perf_counter()
            blend = Scorer(kind, c_blend).fit(train[features], train[f'hit{args.label}'], train['pair'])
            fit_blend = time.perf_counter() - start
        start = time.perf_counter()   # picking for the report half: score all candidates, keep the top 6 of each pair
        m = blend.margin(report[features])
        top6_index(report, rule_report + beta * m)
        timings[f'{kind} fit+pick'] = (fit_blend, time.perf_counter() - start)
        path = os.path.join(args.out_folder, f'picks_{kind}+rule_{tag}.csv')
        picked[f'{kind}+rule'] = write_picks(report, rule_report + beta * m, path)
        say(f'  wrote {path}')
        # training error: the final picker scored on the tune half it was trained on
        tune_score = rule_score(tune) + beta * blend.margin(tune[features])
        train_err[kind] = miss_rate(tune, top6_index(tune, tune_score), args.label)
        cv_err[kind], cv_rule[kind] = cv[i_blend][2][beta], cv[i_blend][1]
        say(f'  training {args.label} s miss rate of the chosen {kind}+rule (tune half, the pairs it was trained on): '
            f'{train_err[kind]:.4f}')
        learned += [kind, f'{kind}+rule']

    # ---- quick check on the report half, straight from the labels ----
    say(f'\nReport-half joint miss rate (lower is better):')
    say(f'{"picker":<16}' + ''.join(f'{t + " s":>9}' for t in TIMES))
    best = {t: oracle_miss(report, t) for t in TIMES}
    rates = {name: {t: miss_rate(report, idx, t) for t in TIMES} for name, idx in picked.items()}
    for name, r in rates.items():
        say(f'{name:<16}' + ''.join(f'{r[t]:>9.3f}' for t in TIMES))
    say(f'{"best of 36":<16}' + ''.join(f'{best[t]:>9.3f}' for t in TIMES))

    say('\nShare of the gap (standard rule -> best of 36) closed:')
    for name in learned:
        closed = [(rates['standard rule'][t] - rates[name][t]) / max(rates['standard rule'][t] - best[t], 1e-9)
                  for t in TIMES]
        say(f'{name:<16}' + ''.join(f'{x:>9.1%}' for x in closed))

    t = args.label
    say(f'\n{t} s miss rate by pair type (report half):')
    say(f'{"pair type":<20}{"pairs":>7}' + ''.join(f'{n:>15}' for n in picked) + f'{"best of 36":>12}')
    for ptype, part in report.groupby('pair_type'):
        n = int(part.groupby('pair')[f'valid{t}'].first().sum())
        if n < 50:
            continue
        cells = ''.join(f'{miss_rate(part, picked[name].intersection(part.index), t):>15.3f}' for name in picked)
        say(f'{ptype:<20}{n:>7}{cells}{oracle_miss(part, t):>12.3f}')

    if train_err:
        rule_tune = miss_rate(tune, top6_index(tune, tune['product'].to_numpy()), t)
        say(f'\nTraining vs. validation vs. test error ({t} s miss rate, lower is better):')
        say('  training = tune half, scored by the final picker that was trained on all of it')
        say('  cross-val = 5-fold cross-validation on the tune half (each fold scored by a picker that never saw it)')
        say('  report = the held-out report half')
        say(f'{"picker":<16}{"training":>10}{"cross-val":>11}{"report":>9}')
        say(f'{"standard rule":<16}{rule_tune:>10.4f}{next(iter(cv_rule.values())):>11.4f}'
            f'{rates["standard rule"][t]:>9.4f}   (no training: the same rule everywhere)')
        for kind in train_err:
            name = f'{kind}+rule'
            say(f'{name:<16}{train_err[kind]:>10.4f}{cv_err[kind]:>11.4f}{rates[name][t]:>9.4f}')

    n_report = report['pair'].nunique()
    say(f'\nTiming (wall-clock seconds; {cpus_available()} CPUs available, no GPU; {versions()}):')
    say(f'  loading the table and adding the within-pair features: {timings["load"]:.1f} s')
    for kind in args.models:
        cv_time, n_fits = timings[f'{kind} cv']
        fit_time, pick_time = timings[f'{kind} fit+pick']
        say(f'  {kind}: choosing settings ({n_fits} cross-validation fits): {cv_time:.1f} s; '
            f'final training on the tune half: {fit_time:.1f} s; picking the top 6 for {n_report} report pairs: '
            f'{pick_time:.2f} s ({1000 * pick_time / max(n_report, 1):.3f} ms per pair)')

    with open(os.path.join(args.out_folder, f'summary_{tag}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
