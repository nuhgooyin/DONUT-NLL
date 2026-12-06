"""Build a training subset of Waymo scenes: a manifest of scenario IDs, and a symlinked data root.

Two subcommands:

  manifest  Read raw training TFRecords (without TensorFlow, via preprocess/waymo_protos) and write
            the scenario_id of every record, one per line, in shard/record order.
              python slurm/make_subset.py manifest --raw_dir data/waymo/raw/training \
                  --first 0 --last 99 --out data_manifests/train_shards000-099.txt --workers 16

  link      Create <dst_root>/waymo/processed/train/scenario_<id>.pkl symlinks (one per manifest ID)
            pointing at <src_root>/waymo/processed/train/, and <dst_root>/waymo/processed/val as a
            symlink to <src_root>/waymo/processed/val. Then verify: counts, broken links, missing IDs.
              python slurm/make_subset.py link --manifest data_manifests/train_shards000-099.txt \
                  --src_root data --dst_root data_sub010

WaymoDataset lists every *.pkl in <data_root>/waymo/processed/<split>/ and follows symlinks, so
`--data_root data_sub010` trains on exactly the manifest's scenes.
"""
import argparse
import os
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO, 'preprocess', 'waymo_protos'))

SHARD_RE = re.compile(r'tfrecord-(\d+)-of-\d+$')


def _read_tfrecord(path):
    # TFRecord layout: uint64 length, uint32 crc, data, uint32 crc
    with open(path, 'rb') as handle:
        while True:
            header = handle.read(12)
            if not header:
                return
            if len(header) < 12:
                raise ValueError(f'{path}: truncated record header')
            (length,) = struct.unpack('<Q', header[:8])
            data = handle.read(length)
            if len(data) < length:
                raise ValueError(f'{path}: truncated record')
            handle.read(4)
            yield data


def scenario_ids(path):
    from waymo_open_dataset.protos import scenario_pb2

    ids = []
    for record in _read_tfrecord(path):
        scenario = scenario_pb2.Scenario.FromString(record)
        if not scenario.HasField('scenario_id'):
            raise ValueError(f'{path}: record {len(ids)} has no scenario_id')
        ids.append(scenario.scenario_id)
    return path, ids


def cmd_manifest(args):
    files = []
    for name in sorted(os.listdir(args.raw_dir)):
        m = SHARD_RE.search(name)
        if m and args.first <= int(m.group(1)) <= args.last:
            files.append(os.path.join(args.raw_dir, name))
    expected = args.last - args.first + 1
    print(f'{len(files)} raw files for shards {args.first}-{args.last}', flush=True)
    if len(files) != expected:
        sys.exit(f'expected {expected} files, found {len(files)}')

    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for path, ids in pool.map(scenario_ids, files):
            results[path] = ids
            print(f'{os.path.basename(path)} {len(ids)}', flush=True)

    all_ids = [i for path in files for i in results[path]]
    if len(set(all_ids)) != len(all_ids):
        sys.exit(f'duplicate scenario IDs: {len(all_ids) - len(set(all_ids))}')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as handle:
        handle.write('\n'.join(all_ids) + '\n')
    print(f'TOTAL {len(all_ids)} scenario IDs -> {args.out}')


def cmd_link(args):
    with open(args.manifest) as handle:
        ids = [line.strip() for line in handle if line.strip()]
    src_train = os.path.realpath(os.path.join(args.src_root, 'waymo', 'processed', 'train'))
    src_val = os.path.realpath(os.path.join(args.src_root, 'waymo', 'processed', 'val'))
    dst_proc = os.path.join(args.dst_root, 'waymo', 'processed')
    dst_train = os.path.join(dst_proc, 'train')
    dst_val = os.path.join(dst_proc, 'val')
    os.makedirs(dst_train, exist_ok=True)

    missing = []
    made = 0
    for scenario_id in ids:
        name = f'scenario_{scenario_id}.pkl'
        target = os.path.join(src_train, name)
        if not os.path.isfile(target):
            missing.append(scenario_id)
            continue
        link = os.path.join(dst_train, name)
        if os.path.islink(link):
            if os.readlink(link) == target:
                continue
            os.remove(link)
        os.symlink(target, link)
        made += 1
    if not os.path.lexists(dst_val):
        os.symlink(src_val, dst_val)

    # Verify.
    entries = list(os.scandir(dst_train))
    links = [e for e in entries if e.is_symlink()]
    broken = [e.name for e in links if not os.path.exists(e.path)]
    not_links = [e.name for e in entries if not e.is_symlink()]
    extra = {e.name for e in entries} - {f'scenario_{i}.pkl' for i in ids}
    val_count = sum(1 for e in os.scandir(dst_val) if e.name.endswith('.pkl'))
    print(f'manifest IDs: {len(ids)}')
    print(f'new links created: {made}')
    print(f'train symlinks: {len(links)}  broken: {len(broken)}  non-symlinks: {len(not_links)}  '
          f'not in manifest: {len(extra)}')
    print(f'missing from {src_train}: {len(missing)}')
    for scenario_id in missing[:50]:
        print(f'  missing {scenario_id}')
    print(f'val -> {os.readlink(dst_val)}: {val_count} scenes')
    if missing or broken or not_links or extra:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('manifest')
    p.add_argument('--raw_dir', default='data/waymo/raw/training')
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--last', type=int, default=99)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    p.set_defaults(func=cmd_manifest)
    p = sub.add_parser('link')
    p.add_argument('--manifest', required=True)
    p.add_argument('--src_root', default='data')
    p.add_argument('--dst_root', required=True)
    p.set_defaults(func=cmd_link)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
