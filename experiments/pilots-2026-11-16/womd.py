# Minimal Waymo Open Motion TFRecord reader (no TensorFlow). Used by tl_check.py.
import os, struct, sys
sys.path.insert(0, os.path.join(os.environ['HOME'], 'mnt/DONUT-NLL/preprocess/waymo_protos'))
from waymo_open_dataset.protos import scenario_pb2
import numpy as np


def scenarios(path, limit=None):
    with open(path, 'rb') as f:
        n = 0
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                return
            length = struct.unpack('<Q', hdr[:8])[0]
            data = f.read(length)
            f.read(4)
            yield scenario_pb2.Scenario.FromString(data)
            n += 1
            if limit and n >= limit:
                return
