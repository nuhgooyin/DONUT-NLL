# Multi-agent Interaction

This folder holds our current work on Waymo's joint prediction task. In the joint task,
two interacting agents are predicted together: you submit 6 pair predictions,
and a pair only counts as correct if both agents are inside Waymo's miss box.

DONUT-NLL is a single-agent model, so the question we started with was how well
its predictions work when combined into pairs. The standard way to do this (used
by MTR) is to take each agent's 6 predictions, form all 36 combinations, and
keep the 6 with the highest product of confidences.

## Setup

Run on Vulcan inside an `salloc` job:

```bash
module load StdEnv/2023 python/3.11 scipy-stack
source ~/envs/donut/bin/activate
```

All scripts that read the prediction or answer-key files import `utils.py` from the TraDiE-policies repo, so copy that file into this folder before running them. We didn't commit it here to avoid having two versions.

The learned-picker scripts (`train_picker.py`, `calibrate_picker.py`) also need LightGBM. We ran them in a separate environment (`source ~/envs/picker/bin/activate` instead of the `donut` one), with the library versions listed in `requirements.txt`. `count_interesting.py` and `pair_states.py` need the project environment instead, because the scene files contain torch tensors.

No Waymo data is in this repo, in line with Waymo's licence: no scenes, prediction files, feature tables or picks CSVs. The `results/` folder only holds summary numbers.

## Scripts

- `measure_collisions.py` (earlier check, not used going forward) checks
  whether the top predictions of two agents overlap more often than the real
  agents did.
- `analyze_collision_cases.py` (earlier check, not used going forward) looks
  at those overlap cases and finds which agent's prediction was the wrong one.
- `count_interesting.py` reads the processed validation scenes and counts how
  many have agents marked by Waymo as interacting (`interesting_mask`, which
  comes from Waymo's `objects_of_interest` field). Scenes with exactly two
  marked agents are saved to a CSV, which we use as our pairs.
- `interaction_tests.py` runs one of three tests, picked by the word you type
  after the file name (`joint`, `crowding` or `radius`). `joint` is the main
  one: given a prediction file, the answer key and optionally a pairs CSV, it
  checks for each pair whether the top 6 combinations contain a correct one,
  and whether any of the 36 do. Without a CSV it falls back to our own pairs
  (agents whose real paths came within 5 m of each other). `crowding` and
  `radius` are earlier single-agent checks.
- `compare_joint_pi.py` runs the joint test on the default and `pi=mean`
  prediction files and shows both results.
- `pair_breakdown.py` repeats the joint test but saves one row per pair and
  checkpoint, then prints the results grouped by pair type
  (vehicle-vehicle, pedestrian-vehicle, etc.).
- `initial_pickers.py` chooses 6 of the 36 combinations for each pair using a
  simple rule and saves the picks to a CSV for the grader. `--check` gives a quick 
  joint miss rate. This allows us to be more informed before attempting to
  enact a machine learning approach for pair prediction.
- `joint_grader.py` scores an existing picker CSV; it does not choose pairs.
  It reports joint miss rate, hard mAP, and Soft mAP for 3 s, 5 s, and 8 s.
  Each pair must have six distinct guesses, and the CSV's `score` is used for
  global mAP ranking. Soft mAP ignores duplicate true-positive picks for the
  same pair; hard mAP counts them as false positives. Use `--split tune` while
  developing and `--split report` for final numbers. The trajectory-shape
  buckets use the stored `traj_type` of the first agent in each pair; unknown
  trajectory types are excluded from mAP. These scores are for our analysis
  subset, not official Waymo challenge scores. MinADE is
  intentionally omitted because picks are only evaluated at 3 s, 5 s, and 8 s.
  Use `--ranking rank` for `ranksum`, whose CSV `score` column is product
  confidence rather than the picker's rank score. Rank-based mAP uses six
  ordinal confidence levels, so it is not directly calibrated against
  confidence-scored mAP.
- `oracle_picker.py` uses the answer key to rank a correct combination first
  whenever one exists. It is the ceiling ("best of 36") that the other pickers
  are compared against.
- `pair_states.py` records where each agent of every pair is at the last seen
  moment (time index 10): position, heading, velocity and whether it was
  observed. These are used for the picker's features.
- `build_pair_features.py` builds the learned picker's table: one row for each
  of the 36 combinations of every pair, with features known at prediction time
  only (confidences, distances and relative positions of the two guesses at
  3/5/8 s, each guess relative to its own agent's position, heading and speed,
  and agent types and speeds), whether the combination was a hit at 3/5/8 s, and
  the pair's half (same MD5 rule as the grader).
- `train_picker.py` trains the learned picker on the tune half. Each
  combination gets the score log(conf_a x conf_b) + beta x (model score), where
  the model is LightGBM's LambdaRank ranker, and the top 6 are kept, so beta = 0
  gives the standard rule exactly. The LightGBM settings and beta are chosen by
  5-fold cross-validation on the tune half (grouped by pair), and the report half
  is only used for the final numbers. There is one picker per time (`--label 3`,
  `5` or `8`). It prints the training, cross-validated and report-half miss rates
  and how long each step took, and writes a picks CSV for the grader. `--drop`
  removes groups of features, for the ablation.
- `calibrate_picker.py` (tried; didn't help, see the experiment history) turns
  the picker's scores into probabilities and averages the three times into one
  picker.
- `grade_many.py` runs `joint_grader.py` on several picks CSVs at once (loading
  the prediction and answer-key files only once) and ends with a compact table.

## Final results: learned pair picker (Dec 2026)

All numbers are on the report half (7,259 pairs), which was never used for
training or for choosing settings. The learned picker is one model per time,
each scored at its own time. Miss rate: lower is better; Soft mAP: higher is
better.

| Picker | Miss 3 s | Miss 5 s | Miss 8 s | Soft mAP 3 s | Soft mAP 5 s | Soft mAP 8 s |
|---|---|---|---|---|---|---|
| Standard rule (top 6 by conf_a x conf_b) | 0.195 | 0.301 | 0.399 | 0.360 | 0.265 | 0.187 |
| Diverse | 0.241 | 0.358 | 0.470 | 0.336 | 0.257 | 0.167 |
| Rank-sum | 0.196 | 0.306 | 0.418 | 0.354 | 0.263 | 0.174 |
| **Learned picker (v5)** | **0.193** | **0.289** | **0.373** | **0.381** | **0.274** | 0.187 |
| Best of 36 (uses the answer key) | 0.085 | 0.139 | 0.191 | 0.848 | 0.724 | 0.683 |

Settings chosen by cross-validation: 3 s: 31 leaves, beta = 1; 5 s: 63 leaves,
beta = 1; 8 s: 15 leaves, beta = 3 (300 trees, learning rate 0.05, min_child 50
for all three).

- **Significance (8 s):** of the 6,920 scoreable pairs, 301 are hit only by the
  learned picker and 122 only by the standard rule (McNemar's test, z = 8.7).
  At 3 s the two are essentially tied.
- **Training vs. validation vs. test error** (each picker at its own time):

  | Time | Picker | Training (tune half) | Cross-validation (tune half) | Report half |
  |---|---|---|---|---|
  | 3 s | standard rule | 0.197 | 0.197 | 0.195 |
  | 3 s | learned picker | 0.164 | 0.191 | 0.193 |
  | 5 s | standard rule | 0.290 | 0.290 | 0.301 |
  | 5 s | learned picker | 0.211 | 0.280 | 0.289 |
  | 8 s | standard rule | 0.390 | 0.390 | 0.399 |
  | 8 s | learned picker | 0.327 | 0.363 | 0.373 |

  Training is the final picker scored on the tune half it was trained on, so it
  is lower; cross-validation predicted the report half closely.
- **Why it works (8 s ablation, report half / cross-validation):** all
  features 0.373 / 0.3634; without the own-motion features 0.376 / 0.3693;
  without the interaction geometry (distance and ahead) 0.393 / 0.3811; without
  any geometry 0.399 / 0.3888, the same as the standard rule. The gain comes
  from how the two guesses relate in space.
- **By pair type (8 s, standard rule -> learned picker):** vehicle-vehicle
  0.377 -> 0.348 (5,476 pairs); pedestrian-vehicle 0.428 -> 0.414 (956);
  cyclist-vehicle 0.586 -> 0.580 (483).
- **Speed** (8 CPUs, no GPU): final training takes 2-4 s per time, and picking
  the top 6 for all 7,259 report pairs takes about 0.5 s (about 0.06 ms per
  pair). Choosing the settings (30 cross-validation fits) takes about 85 s per
  time.
- **Reproducibility:** rerunning v5 on Dec 8 (`results/v5_rerun`) gave
  identical cross-validated and report-half numbers.

## Experiment history

- **Earlier versions** (Nov 29-30; their summaries aren't in the repo): the
  first learned-picker pipeline, then within-pair features and a pairwise
  ranking model, then blends of a model with the standard rule's score, and
  LightGBM LambdaRank. Most models alone lost to the standard rule; blending in
  its score fixed this.
- **v4** (`results/v4`): LightGBM LambdaRank blended with the rule, with the
  settings and beta chosen by cross-validation; 36 features. 8 s report miss
  rate 0.376.
- **v5, final** (`results/v5`): added 16 own-motion features (each guess
  relative to its own agent's current position, heading and speed), for 52
  features. 8 s report miss rate 0.373 (cross-validation 0.3634).
- **v6, not kept** (`results/v6`): added 21 same-mode features linking each
  guess to DONUT-NLL's own modes. Same-mode combinations were barely more often
  hits (7.1% vs. 6.9%) and cross-validation got worse (0.3723 vs. 0.3634).
- **v5 rerun** (`results/v5_rerun`): the same v5 setup with the training error
  and timing added; identical results.
- **Calibration and a combined picker, not kept** (`results/calibration`):
  logistic regression turned each time's picker score into a probability (from
  the score alone, or the score plus information about the pair), and the three
  times' probabilities were averaged into one picker. The rules for choosing
  were fixed beforehand and applied on the tune half only. Fitted over all 36
  combinations, the score was not a good guide across pairs: many low-score
  combinations are still hits when an agent's guesses all lie close together.
  The probabilities ranked picks worse than the raw score (3 s tune-half Soft
  mAP 0.163 vs. 0.393), and the combined picker was far worse than the standard
  rule (tune-half miss rate 0.373 / 0.548 / 0.736 vs. 0.197 / 0.290 / 0.390). So
  the raw scores were kept, and the report half was not used for this.

## Results so far (as of Oct 20, 2026)

All results use the released DONUT-NLL checkpoint with the default window
policy (`samples/tune/full_default/merged/mAP_rectangles.pkl`) and the answer
key `samples/gt_val.pkl`.

14,573 of the 44,097 validation scenes (33%) have exactly two
Waymo-marked agents, and in all of them both agents are ones we predict. 29,497
scenes have none and 27 have one.

Results of the joint test on the Waymo-marked pairs:

| Checkpoint | Pairs used | Correct pair in top 6 | Correct pair among all 36 | Gap |
|---|---|---|---|---|
| 3 s | 14,543 | 80.4% | 91.9% | 11.5 pts |
| 5 s | 14,497 | 70.5% | 86.4% | 15.9 pts |
| 8 s | 13,903 | 60.5% | 81.0% | 20.5 pts |

"Pairs used" leaves out pairs where an agent has no real position at that
checkpoint. On our own pairs (88,501 pairs, 64,324 used at 8 s) the numbers are
close: 61.8% vs 83.6% at 8 s.

So at 8 s the standard method throws away a correct pair prediction for about 1
in 5 pairs. That gap is what we're trying to recover with a better way of
choosing the 6 pairs. It shows how much room there is, not how much a picker can
actually get back, since the correct combination is only obvious once you know
the real future.

We also checked whether predictions collide. Predicted agents overlap about as
often as real ones do, and re-ranking pairs to avoid overlaps barely changes the joint miss rate (0.395 to
0.393 at 8 s). Thus, collision avoidance has been dropped as a direction to move forward with.

Reading the sampling code, it can be seen that the 3,000 samples per agent are drawn separately
for each agent, so sample 17 for one agent has no connection to sample 17 for
another. Building pair predictions directly from samples isn't possible with
the current sampling. The model's 6 modes are different: during prediction,
mode k of each agent only attends to mode k of the other agents, so same-mode
pairs might be consistent with each other. Training scores each agent on its
own, though, so this needs testing.

We also reran the joint test with `pi=mean` confidences (Experiment 0004's predictions). The results were very close to the default confidences' 60.5% kept vs. 81.0% among all 36 at 8 s, so this confidence setting does not affect the gap very much.

Breaking the joint test down by pair type (`pair_breakdown.py`), at 8 s:

| Pair type | Pairs | Kept | Among all 36 | Gap | Pairs lost |
|---|---|---|---|---|---|
| vehicle-vehicle | 10,913 | 62.2% | 82.9% | 20.8 pts | 2,269 |
| pedestrian-vehicle | 2,001 | 59.6% | 76.8% | 17.2 pts | 344 |
| cyclist-vehicle | 979 | 44.8% | 68.2% | 23.4 pts | 229 |

It can be seen that vehicle-vehicle pairs make up about 80% of the pairs
where a correct combination existed but wasn't kept, so that's
where a better picker has the most to gain. Cyclist-vehicle pairs have the
largest gap (23.4 points), but there are only 979 of them, so they account for
few of the lost pairs. We left out cyclist-cyclist (10 pairs) and
pedestrian-pedestrian (3 pairs), since with so few pairs one result changes
the percentage a lot. The totals across all types match the main joint test
above.

## Limitations

- These aren't official Waymo joint scores and can't be compared directly with
  MTR or MTR++. That is, we use a subset of the regular validation set instead of the
  official interactive set. The local grader reports hard and Soft mAP over
  represented object types and trajectory-shape buckets. It estimates current
  heading for the miss-box check because the stored answer key does not contain it. Treat these as
  internally comparable picker scores, not official Waymo challenge results.

## Task List

Note: Tasks 1 and 2 are being worked on concurrently.

1. Grader **(implemented; product baseline cluster-validated)**: `joint_grader.py` scores any CSV of six pair predictions with joint miss rate, hard mAP, and Soft mAP. The product baseline's 8 s all-pairs miss rate matches `interaction_tests.py` at 0.395. Scenes are split into a tune half and a report half using the group's existing split from EXPERIMENTS.md (even MD5 hash of the scenario ID = tune, odd = report). Develop on the tune half and report only the report-half results. Next, compare the product mAP with an answer-key oracle picker that ranks a correct pair first whenever one exists.
2. Hand-made picker **(done)**: score the 36 combinations with rules we write ourselves. A first version is in `initial_pickers.py`, with three rules that only use confidences (product baseline, diverse, ranksum). Planned next are rules that use the predicted paths, for example favouring pairs where one agent clearly reaches a crossing point before the other. Another idea to test could be to pair the same mode for both agents (mode 1 with mode 1, and so on), since DONUT-NLL predicts each mode for all agents together.
3. Learned picker **(done: `train_picker.py`, v5)**: a small model that predicts which combinations are correct from features such as both confidences, the distance between the two paths, whether they cross, and whether they come from the same mode. Trained on the tune half and reported on the report half.
4. Improvements **(done: ablation with `--drop`)**: remove features one at a time to see which ones matter.
5. Final write-up: Report findings. **(in the final report)**

If possible, we should also run on Waymo's official
interactive validation set for a direct comparison with MTR/MTR++.

## Reproducing Main Tests

```bash
python count_interesting.py /scratch/nuhgoyin/DONUT-NLL/data/waymo/processed/val waymo_pairs.csv

python interaction_tests.py joint /scratch/nuhgoyin/DONUT-NLL/samples/tune/full_default/merged/mAP_rectangles.pkl /scratch/nuhgoyin/DONUT-NLL/samples/gt_val.pkl waymo_pairs.csv

python pair_breakdown.py /scratch/nuhgoyin/DONUT-NLL/samples/tune/full_default/merged/mAP_rectangles.pkl /scratch/nuhgoyin/DONUT-NLL/samples/gt_val.pkl waymo_pairs.csv pair_rows.csv
```

## Reproducing the Learned Picker

Run `pair_states.py` in the project environment and the rest in the picker
environment (see Setup):

```bash
python pair_states.py /scratch/nuhgoyin/DONUT-NLL/data/waymo/processed/val waymo_pairs.csv pair_states.csv

python build_pair_features.py /scratch/nuhgoyin/DONUT-NLL/samples/tune/full_default/merged/mAP_rectangles.pkl /scratch/nuhgoyin/DONUT-NLL/samples/gt_val.pkl pair_states.csv pair_features.csv.gz

for L in 3 5 8; do python train_picker.py pair_features.csv.gz results_v5 --models lgbm --tune --label $L; done

python joint_grader.py results_v5/picks_lgbm+rule_label8_tuned.csv /scratch/nuhgoyin/DONUT-NLL/samples/tune/full_default/merged/mAP_rectangles.pkl /scratch/nuhgoyin/DONUT-NLL/samples/gt_val.pkl --split report
```

For the ablation, add for example `--drop distance ahead` to the
`train_picker.py` line. The calibration experiment:

```bash
python calibrate_picker.py pair_features.csv.gz calibration
python grade_many.py /scratch/nuhgoyin/DONUT-NLL/samples/tune/full_default/merged/mAP_rectangles.pkl /scratch/nuhgoyin/DONUT-NLL/samples/gt_val.pkl --split tune calibration/tune/picks_*.csv
```

## Results Folder

- `grades/`: grader outputs on the report half for every picker.
- `v4/`, `v5/`, `v6/`: `train_picker.py` summaries for each version (v5 is the
  final picker).
- `v5_rerun/`: the v5 rerun, with the training error and timing. The file
  names say `no-samemode` because the rerun dropped those columns explicitly;
  it uses the same 52 features as v5.
- `calibration/`: the calibration experiment's summary and its tune-half grades.

## Grading Picker Output

Run the product picker to create a picks CSV, then grade either the tune or
report half. The same prediction and answer-key files are used for both:

```bash
python initial_pickers.py /scratch/nuhgoyin/DONUT-NLL/samples/tune/full_default/merged/mAP_rectangles.pkl waymo_pairs.csv product product_picks.csv

python joint_grader.py product_picks.csv /scratch/nuhgoyin/DONUT-NLL/samples/tune/full_default/merged/mAP_rectangles.pkl /scratch/nuhgoyin/DONUT-NLL/samples/gt_val.pkl --split tune
python joint_grader.py product_picks.csv /scratch/nuhgoyin/DONUT-NLL/samples/tune/full_default/merged/mAP_rectangles.pkl /scratch/nuhgoyin/DONUT-NLL/samples/gt_val.pkl --split report
```

Run the grader's unit tests with `python -m unittest test_joint_grader.py`.
