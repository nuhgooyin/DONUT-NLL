"""Count records (Waymo scenarios) in TFRecord files by reading only their length headers.

  python slurm/count_tfrecords.py data/waymo/raw/training/*tfrecord*
Prints one line per file and a total. Use it to check that preprocessing produced one
processed file per scenario.
"""
import os
import struct
import sys


def count_records(path):
    count = 0
    with open(path, 'rb') as handle:
        while True:
            header = handle.read(12)  # uint64 length + uint32 crc
            if not header:
                return count
            if len(header) < 12:
                raise ValueError(f'{path}: truncated record header after {count} records')
            (length,) = struct.unpack('<Q', header[:8])
            handle.seek(length + 4, os.SEEK_CUR)  # data + uint32 crc
            count += 1


if __name__ == '__main__':
    total = 0
    for path in sys.argv[1:]:
        n = count_records(path)
        total += n
        print(f'{os.path.basename(path)} {n}')
    print(f'TOTAL {total}')
