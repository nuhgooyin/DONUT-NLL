"""Calibrates the learned picker's scores, and builds one combined picker for all three times.

Usage:
    python calibrate_picker.py <pair_features.csv.gz> <out_folder>

Why: the learned picker from train_picker.py has two gaps.
  1. Its score, log(conf_a * conf_b) + beta * model score, is only meant to ORDER the 36 candidates of one pair.
     Waymo's mAP and Soft mAP also compare picks ACROSS pairs (one ranking per object type and trajectory shape),
     so a score of 2 in one pair should mean the same chance of being right as a score of 2 in another pair.
     Calibration turns the score into a probability of being a hit.
  2. There are three separate pickers, one per time (3, 5, 8 s), each scored only at its own time. A real
     submission is ONE set of 6 picks per pair, scored at all three times. The combined picker averages the
     three times' probabilities into one score per candidate and keeps the top 6.

The three pickers reuse the settings that v5's cross-validation chose on the tune half
(results/v5/summary_label*_tuned.txt): 3 s: 31 leaves, beta = 1; 5 s: 63 leaves, beta = 1; 8 s: 15 leaves,
beta = 3 (300 trees, learning rate 0.05 and min_child 50 for all three). The samemode features are not used,
so the v5 table and the v6 table (built with naive.pkl) both give the same 52 features.

Here are the steps. Everything is chosen on the tune half; the report half is only scored at the very end,
with the grader:

    1. Out-of-fold scores on the tune half, using the same 5 folds as train_picker.py (grouped by pair): each fold
       is scored by a picker trained on the other 4. As a check, the mean miss rate over the folds should match
       v5's cross-validated numbers (0.1907 / 0.2800 / 0.3634 at 3 / 5 / 8 s).
    2. Two ways to turn a score into a probability, each a logistic regression fitted on the out-of-fold scores:
         platt     the score alone. This never changes any ordering, so on its own it can't change mAP; it only
                   puts the three times on the same scale, so that they can be averaged.
         context   the score, plus things that are the same for all 36 candidates of a pair: the pair's best
                   score, the log-sum-exp of its scores, its best rule score, both agents' current speeds and
                   types, how far apart they are now and the angle between their headings. Inside a pair, this
                   keeps the picker's order (so the miss rate doesn't change), but across pairs it can move some
                   picks up or down, which is what mAP looks at.
       Both are checked on the tune half by cross-fitting (each fold's probabilities come from a calibrator fitted
       on the other 4 folds): log loss and Brier score (lower is better), and a reliability table for the picked
       candidates (mean predicted probability vs. how often they were actually hits).
    3. The combined picker: the mean of the three times' probabilities (platt or context), top 6 per pair.
    4. Picks CSVs, in the usual format, for the tune half (out-of-fold, in <out_folder>/tune) and for the report
       half (pickers and calibrators trained on the whole tune half, in <out_folder>/report):
         picks_rule.csv               standard rule (score = conf_a * conf_b)
         picks_lgbm{t}.csv            learned picker for time t, with the same score as train_picker.py (raw)
         picks_lgbm{t}_context.csv    the same picks, with the context probability as the score
         picks_combined_platt.csv     one picker for all three times (mean of the platt probabilities)
         picks_combined_context.csv   one picker for all three times (mean of the context probabilities)
       A platt version of each single-time picker isn't written, since it would rank everything exactly like
       the raw score.

Decision rules, fixed before looking at any results:
    - Single-time pickers: use the context probability as the score if it gives a higher tune-half Soft mAP at
      that time than the raw score; otherwise keep the raw score.
    - Combined picker: keep the variant (platt or context) with the higher tune-half Soft mAP, averaged over
      3 / 5 / 8 s.
    Then grade the report half once (grade_many.py), for the standard rule and the chosen versions.

The tune-half miss rates at 3 / 5 / 8 s of every picker are printed straight from the labels. Everything is
printed and also saved to <out_folder>/summary_calibration.txt, with timing at the end.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train_picker as tp

TIMES = tp.TIMES
# (LightGBM settings, beta) chosen by v5's cross-validation for the lgbm+rule picker at each time
SETTINGS = {'3': (tp.LGBM_GRID[0], 1.0), '5': (tp.LGBM_GRID[2], 1.0), '8': (tp.LGBM_GRID[1], 3.0)}
V5_CV = {'3': 0.1907, '5': 0.2800, '8': 0.3634}
PAIR_COLS = ['speed_a', 'speed_b', 'cur_dist', 'head_diff', 'ped_a', 'cyc_a', 'ped_b', 'cyc_b']
N_FOLDS = 5


def platt_inputs(part, s):
    return s[:, None]


def context_inputs(part, s):
    """The score, plus columns that are the same for all 36 candidates of a pair."""
    pair = part['pair'].to_numpy()
    s_max = pd.Series(s).groupby(pair).transform('max').to_numpy()
    lse = s_max + np.log(pd.Series(np.exp(s - s_max)).groupby(pair).transform('sum').to_numpy())
    g = part.groupby('pair')
    best_rule = g['log_product'].transform('max').to_numpy()
    # these columns describe the pair's current state, so they are the same for all 36 candidates; taking the
    # pair's first value makes sure of it (so the calibrator can never reorder candidates inside a pair)
    same = [g[c].transform('first').to_numpy(dtype=float) for c in PAIR_COLS]
    return np.column_stack([s, s_max, lse, best_rule] + same)


CALIBRATORS = {'platt': platt_inputs, 'context': context_inputs}


def fit_calibrator(x, y):
    """Logistic regression; column 0 is always the picker's score."""
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000)).fit(x, y)


def log_loss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(part, chosen, p, t, bins=5):
    """For the picked candidates of scoreable pairs: mean predicted probability vs. actual hit rate, by quantile bin."""
    rows = part.loc[chosen]
    keep = rows[f'valid{t}'].to_numpy() == 1
    pp = pd.Series(p, index=part.index).loc[chosen].to_numpy()[keep]
    hit = rows[f'hit{t}'].to_numpy()[keep]
    edges = np.unique(np.quantile(pp, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, pp, side='right') - 1, 0, len(edges) - 2)
    return [(float(pp[which == b].mean()), float(hit[which == b].mean()), int((which == b).sum()))
            for b in range(len(edges) - 1) if (which == b).any()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('features')
    ap.add_argument('out_folder')
    args = ap.parse_args()
    if tp.LGBMRanker is None:
        raise SystemExit('This needs LightGBM: pip install --no-index lightgbm')
    for folder in ('tune', 'report'):
        os.makedirs(os.path.join(args.out_folder, folder), exist_ok=True)
    lines = []

    def say(text=''):
        print(text, flush=True)
        lines.append(text)

    start_all = time.perf_counter()
    df = tp.load(args.features)
    features = [c for g, cols in tp.FEATURE_GROUPS.items() if g != 'samemode' for c in cols if c in df.columns]
    tune, report = df[df['half'] == 'tune'], df[df['half'] == 'report']
    say(f'Features used: {len(features)} (v5 used 52)   tune half: {tune["pair"].nunique()} pairs   '
        f'report half: {report["pair"].nunique()} pairs')
    timing = {'load': time.perf_counter() - start_all}

    # ---- 1. out-of-fold scores on the tune half, and the final pickers' scores on the report half ----
    folds = list(GroupKFold(n_splits=N_FOLDS).split(tune, groups=tune['pair']))
    fold_of = np.empty(len(tune), dtype=int)
    for k, (_, val_idx) in enumerate(folds):
        fold_of[val_idx] = k
    oof, rep = {}, {}
    say('\n1. Out-of-fold scores (check: the mean over the folds should match v5 cross-validation)')
    start = time.perf_counter()
    for t in TIMES:
        settings, beta = SETTINGS[t]
        s = np.empty(len(tune))
        fold_miss = []
        for fit_idx, val_idx in folds:
            fit, val = tune.iloc[fit_idx], tune.iloc[val_idx]
            fit = fit[fit[f'valid{t}'] == 1]
            m = tp.Scorer('lgbm', settings).fit(fit[features], fit[f'hit{t}'], fit['pair']).margin(val[features])
            s[val_idx] = tp.rule_score(val) + beta * m
            fold_miss.append(tp.miss_rate(val, tp.top6_index(val, s[val_idx]), t))
        oof[t] = s
        train = tune[tune[f'valid{t}'] == 1]
        final = tp.Scorer('lgbm', settings).fit(train[features], train[f'hit{t}'], train['pair'])
        rep[t] = tp.rule_score(report) + beta * final.margin(report[features])
        say(f'  {t} s picker ({tp.describe("lgbm", settings)}, beta = {beta:g}): mean {t} s miss rate over the '
            f'{N_FOLDS} folds = {np.mean(fold_miss):.4f}   (v5: {V5_CV[t]:.4f})')
    timing['pickers'] = time.perf_counter() - start

    # ---- 2. calibration, checked on the tune half by cross-fitting ----
    say('\n2. Calibration on the tune half (cross-fitted; lower is better)')
    say(f'{"time":<6}{"calibrator":<12}{"log loss":>10}{"Brier":>9}{"score weight":>14}')
    start = time.perf_counter()
    prob_tune, prob_rep, ok_context = {}, {}, {}
    for t in TIMES:
        y = tune[f'hit{t}'].to_numpy()
        ok = tune[f'valid{t}'].to_numpy() == 1
        base = float(y[ok].mean())
        say(f'{t + " s":<6}{"(constant)":<12}{log_loss(y[ok], np.full(ok.sum(), base)):>10.4f}'
            f'{np.mean((base - y[ok]) ** 2):>9.4f}')
        for name, inputs in CALIBRATORS.items():
            x_tune = inputs(tune, oof[t])
            p = np.empty(len(tune))
            for k in range(N_FOLDS):
                cal = fit_calibrator(x_tune[ok & (fold_of != k)], y[ok & (fold_of != k)])
                p[fold_of == k] = cal.predict_proba(x_tune[fold_of == k])[:, 1]
            prob_tune[t, name] = p
            cal = fit_calibrator(x_tune[ok], y[ok])
            weight = float(cal[-1].coef_[0][0])   # weight of the picker's score (scaled); must be > 0
            prob_rep[t, name] = cal.predict_proba(inputs(report, rep[t]))[:, 1]
            if name == 'context':
                ok_context[t] = weight > 0
            say(f'{"":<6}{name:<12}{log_loss(y[ok], p[ok]):>10.4f}{np.mean((p[ok] - y[ok]) ** 2):>9.4f}{weight:>14.3f}')
    for t in TIMES:
        if not ok_context[t]:
            say(f'  Note: the context calibrator at {t} s gave the score a negative weight, so it would reorder '
                f'candidates inside a pair. Its picks files are skipped.')
    timing['calibration'] = time.perf_counter() - start

    say('\nReliability on the tune half: the picked top 6 of each picker (cross-fitted), in 5 equal-size groups')
    say('by predicted probability: mean predicted probability -> actual hit rate (number of picks)')
    for t in TIMES:
        chosen = tp.top6_index(tune, oof[t])
        for name in CALIBRATORS:
            cells = '   '.join(f'{a:.3f} -> {b:.3f} ({n})' for a, b, n in reliability(tune, chosen, prob_tune[t, name], t))
            say(f'  {t} s {name:<8} {cells}')

    # ---- 3. the combined picker ----
    start = time.perf_counter()
    comb_tune = {name: np.mean([prob_tune[t, name] for t in TIMES], axis=0) for name in CALIBRATORS}
    comb_rep = {name: np.mean([prob_rep[t, name] for t in TIMES], axis=0) for name in CALIBRATORS}
    tp.top6_index(report, comb_rep['context'])
    timing['combined pick'] = time.perf_counter() - start

    # ---- tune-half miss rates straight from the labels ----
    pickers = {'standard rule': tp.top6_index(tune, tune['product'].to_numpy())}
    for t in TIMES:
        pickers[f'lgbm {t} s'] = tp.top6_index(tune, oof[t])
    for name in CALIBRATORS:
        pickers[f'combined {name}'] = tp.top6_index(tune, comb_tune[name])
    say('\n3. Tune-half joint miss rate (out-of-fold; lower is better). Each single-time picker is scored at all')
    say('three times here; in the main results each one is only used at its own time.')
    say(f'{"picker":<20}' + ''.join(f'{t + " s":>9}' for t in TIMES))
    for name, idx in pickers.items():
        say(f'{name:<20}' + ''.join(f'{tp.miss_rate(tune, idx, t):>9.4f}' for t in TIMES))
    say(f'{"best of 36":<20}' + ''.join(f'{tp.oracle_miss(tune, t):>9.4f}' for t in TIMES))

    # ---- 4. picks files ----
    for half, part, scores, comb in (('tune', tune, oof, comb_tune), ('report', report, rep, comb_rep)):
        probs = prob_tune if half == 'tune' else prob_rep
        folder = os.path.join(args.out_folder, half)
        tp.write_picks(part, part['product'].to_numpy(), os.path.join(folder, 'picks_rule.csv'))
        for t in TIMES:
            tp.write_picks(part, scores[t], os.path.join(folder, f'picks_lgbm{t}.csv'))
            if ok_context[t]:
                tp.write_picks(part, probs[t, 'context'], os.path.join(folder, f'picks_lgbm{t}_context.csv'))
        for name in CALIBRATORS:
            tp.write_picks(part, comb[name], os.path.join(folder, f'picks_combined_{name}.csv'))
    say(f'\nWrote the picks files to {os.path.join(args.out_folder, "tune")} and {os.path.join(args.out_folder, "report")}')

    n_report = report['pair'].nunique()
    say(f'\nTiming (wall-clock seconds; {tp.cpus_available()} CPUs available, no GPU; {tp.versions()}):')
    say(f'  loading the table: {timing["load"]:.1f} s')
    say(f'  three pickers, {N_FOLDS} out-of-fold fits + 1 final fit each: {timing["pickers"]:.1f} s')
    say(f'  calibration (2 calibrators x 3 times, cross-fitted + final): {timing["calibration"]:.1f} s')
    say(f'  combined picker, averaging and picking the top 6 for {n_report} report pairs: '
        f'{timing["combined pick"]:.2f} s ({1000 * timing["combined pick"] / max(n_report, 1):.3f} ms per pair)')
    say(f'  total: {time.perf_counter() - start_all:.1f} s')

    with open(os.path.join(args.out_folder, 'summary_calibration.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
