"""Compare matched Waymo validation exports for the smoothness experiments."""

import argparse
import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path


ARMS = {'baseline': 0.0, 'smoothness': 0.05}
SWEEP_ARMS = {'smoothness-0.01': 0.01, 'smoothness-0.10': 0.10}


def matching_runs(arm_locations, expected_steps):
    runs = {}
    for name, (weight, validation_dir) in arm_locations.items():
        path = validation_dir / f'{name}-val.metrics.json'
        with path.open(encoding='utf-8') as handle:
            run = json.load(handle)
        if run['model_name'] != name or run['lambda_smooth'] != weight:
            raise ValueError(f'Unexpected model or regularization weight in {path}')
        if run['evaluation']['dataset'] != 'waymo' or run['evaluation']['split'] != 'val':
            raise ValueError(f'Expected Waymo validation metrics in {path}')
        if not run['coverage']['target_agents']:
            raise ValueError(f'No evaluation targets in {path}')
        runs[name] = run

    baseline = runs['baseline']
    for name, run in runs.items():
        for field in ('evaluation', 'coverage', 'training_steps', 'training'):
            if baseline[field] != run[field]:
                raise ValueError(f'{name} differs from the baseline in {field}')
    steps = baseline['training_steps']
    if not isinstance(steps, int) or steps <= 0:
        raise ValueError('Checkpoints must record the actual optimizer step')
    if expected_steps is not None and steps != expected_steps:
        raise ValueError(f'Expected {expected_steps} optimizer steps, found {steps}')
    return runs


def score_waymo(runs, arm_locations, tradie_dir, gt_path):
    tradie_dir = tradie_dir.resolve()
    if not (tradie_dir / 'eval_waymo.py').is_file():
        raise FileNotFoundError(f'Could not find eval_waymo.py in {tradie_dir}')
    revision = subprocess.check_output(
        ['git', '-C', str(tradie_dir), 'rev-parse', 'HEAD'], text=True,
    ).strip()
    sys.path.insert(0, str(tradie_dir))
    from eval_waymo import compute_metrics, load_data

    ground_truth = load_data(gt_path)
    scored = {}
    expected_targets = None
    for name, run in runs.items():
        if not run['prediction_file']:
            raise ValueError(f'{name} is missing its Waymo prediction export')
        prediction_path = arm_locations[name][1] / Path(run['prediction_file']).name
        with prediction_path.open('rb') as handle:
            predictions = pickle.load(handle)
        targets = {scene: set(agents) for scene, agents in predictions.items()}
        if expected_targets is None:
            expected_targets = targets
        elif targets != expected_targets:
            raise ValueError('The Waymo prediction exports cover different scenes or agents')
        if len(predictions) != run['coverage']['scenes_with_targets']:
            raise ValueError(f'{name} prediction export disagrees with its scene count')
        if sum(map(len, targets.values())) != run['coverage']['target_agents']:
            raise ValueError(f'{name} prediction export disagrees with its agent count')
        missing = predictions.keys() - ground_truth.keys()
        if missing:
            raise ValueError(f'Ground truth is missing {len(missing)} predicted scenarios')
        # Keep the full set of GT agents in each scene for overlap scoring.
        subset = {scene: ground_truth[scene] for scene in predictions}
        try:
            scored[name] = compute_metrics(subset, predictions)
        except KeyError as error:
            raise ValueError(f'{name} prediction or ground-truth data is missing key {error.args[0]!r}') from error
    return scored, revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation_dir', type=Path)
    parser.add_argument('--reference_dir', type=Path,
                        help='Include the 0.01 and 0.10 sweep exports from validation_dir and use '
                             'the existing 0 and 0.05 exports from this directory.')
    parser.add_argument('--expected_steps', type=int)
    parser.add_argument('--tradie_dir', type=Path, help='TraDiE-policies checkout for native mode scoring.')
    parser.add_argument('--gt_path', type=Path, help='Trusted TraDiE Waymo validation ground-truth pickle.')
    args = parser.parse_args()
    if (args.tradie_dir is None) != (args.gt_path is None):
        parser.error('--tradie_dir and --gt_path must be supplied together')

    validation_dir = args.validation_dir
    reference_dir = args.reference_dir or validation_dir
    if args.reference_dir is not None and reference_dir.resolve() == validation_dir.resolve():
        parser.error('The sweep validation and reference directories must be different')
    arm_locations = {name: (weight, reference_dir) for name, weight in ARMS.items()}
    if args.reference_dir is not None:
        arm_locations.update({name: (weight, validation_dir) for name, weight in SWEEP_ARMS.items()})
    runs = matching_runs(arm_locations, args.expected_steps)
    waymo_metrics, scorer_revision = ({}, None)
    if args.tradie_dir is not None:
        waymo_metrics, scorer_revision = score_waymo(runs, arm_locations, args.tradie_dir, args.gt_path)

    rows = []
    for name, run in sorted(runs.items(), key=lambda item: item[1]['lambda_smooth']):
        rows.append({
            'model': name,
            'lambda_smooth': run['lambda_smooth'],
            'training_steps': run['training_steps'],
            'validation_scenes': run['coverage']['scenes_seen'],
            'target_agents': run['coverage']['target_agents'],
            **run['metrics'],
            **{f'waymo_{metric}': value for metric, value in waymo_metrics.get(name, {}).items()},
        })
    metrics = rows[0].keys() - {'model', 'lambda_smooth', 'training_steps', 'validation_scenes', 'target_agents'}
    changes = {
        row['model']: {
            key: row[key] - rows[0][key]
            for key in sorted(metrics) if rows[0][key] is not None and row[key] is not None
        }
        for row in rows[1:]
    }
    comparison = {
        'status': 'measured',
        'evaluation': runs['baseline']['evaluation'],
        'coverage': runs['baseline']['coverage'],
        'training': runs['baseline']['training'],
        'checkpoints': {name: run['checkpoint'] for name, run in runs.items()},
        'tradie_scorer_revision': scorer_revision,
        'ground_truth_path': str(args.gt_path) if args.gt_path is not None else None,
        'models': rows,
        'smoothness_minus_baseline': changes['smoothness'],
    }
    if args.reference_dir is not None:
        comparison['reference_validation_dir'] = str(reference_dir.resolve())
        comparison['delta_vs_baseline'] = changes
    with (validation_dir / 'comparison.json').open('w', encoding='utf-8') as handle:
        json.dump(comparison, handle, indent=2, allow_nan=False)
        handle.write('\n')
    with (validation_dir / 'comparison.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {validation_dir / "comparison.json"} and {validation_dir / "comparison.csv"}')


if __name__ == '__main__':
    main()
