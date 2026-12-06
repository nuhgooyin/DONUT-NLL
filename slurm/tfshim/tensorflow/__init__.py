# Minimal stand-in for tf.data.TFRecordDataset(...).as_numpy_iterator(); reads raw TFRecord bytes.
import struct


class _TFRecordDataset:
    def __init__(self, path):
        self.path = path

    def as_numpy_iterator(self):
        # TFRecord layout: uint64 length, uint32 crc, data, uint32 crc
        with open(self.path, 'rb') as handle:
            while True:
                header = handle.read(12)
                if not header:
                    return
                (length,) = struct.unpack('<Q', header[:8])
                data = handle.read(length)
                handle.read(4)
                yield data


class data:
    TFRecordDataset = _TFRecordDataset
