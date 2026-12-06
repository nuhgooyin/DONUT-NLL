"""Deterministic split of Waymo validation scenes into a tune half and a report half.

A scene's part depends only on its scenario ID: h = int(md5(scenario_id).hexdigest(), 16).
  report: h % 2 == 1     (never used for tuning; final numbers only)
  tune:   h % 2 == 0
  screen: h % 4 == 0     (half of tune; used for the parameter sweeps)

  python slurm/split_val.py split <in.pkl> <out_prefix> [part ...]
      Load any scenario-keyed pickle (samples, gt, predictions) and write
      <out_prefix>-<part>.pkl for each part (default: tune report screen).
  python slurm/split_val.py link <processed_dir> <out_dir> <part>
      Symlink the processed scene files (scenario_<id>.pkl) of one part into
      <out_dir>, so sample_donut_nll.py can sample just that part.
"""
import hashlib
import os
import pickle
import sys
from pathlib import Path

PARTS = ('tune', 'report', 'screen')


def part_of(scenario_id: str) -> set:
    h = int(hashlib.md5(scenario_id.encode()).hexdigest(), 16)
    parts = {'report'} if h % 2 else {'tune'}
    if h % 4 == 0:
        parts.add('screen')
    return parts


def split(in_path, out_prefix, parts):
    with open(in_path, 'rb') as f:
        db = pickle.load(f)
    for part in parts:
        sub = {k: v for k, v in db.items() if part in part_of(k)}
        out = f'{out_prefix}-{part}.pkl'
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'wb') as f:
            pickle.dump(sub, f)
        print(f'{part}: {len(sub)} of {len(db)} scenes -> {out}')


def link(processed_dir, out_dir, part):
    processed_dir, out_dir = Path(processed_dir).resolve(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for entry in os.scandir(processed_dir):
        name = entry.name
        if not (name.startswith('scenario_') and name.endswith('.pkl')):
            continue
        if part in part_of(name[len('scenario_'):-len('.pkl')]):
            dst = out_dir / name
            if not dst.exists():
                dst.symlink_to(processed_dir / name)
            n += 1
    print(f'{part}: linked {n} scenes into {out_dir}')


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'split':
        split(sys.argv[2], sys.argv[3], sys.argv[4:] or PARTS)
    elif len(sys.argv) == 5 and sys.argv[1] == 'link':
        link(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
