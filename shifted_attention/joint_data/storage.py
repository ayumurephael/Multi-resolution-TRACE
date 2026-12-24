"""Atomic I/O and identities shared between offline compiler and public loader."""
import contextlib
import hashlib
import json
import os
from pathlib import Path

import numpy as np

RAW, PARENT, CROPS = 'raw-replay-v1', 'parent-tsad-v1', 'root-crops-v1'
PARTS = (RAW, PARENT, CROPS)
SPLITS = ('train', 'validation', 'test')
PILOT = np.r_[1:33, 14985:15017, 29969:30001]
INT = np.dtype('<i8')
INDEX = np.dtype([('uid','S32')] + [(n,INT) for n in
    ('shard','T','N','x_offset','y_offset','old_index')])
CROP_INDEX = np.dtype([('uid','S32')] + [(n,INT) for n in
    ('seed','step','old_index','begin','end','ref_begin','ref_end')] +
    [('R_crop','?',128), ('K_crop','?',128)])
TRAIN_SHA17 = "bb264ad0f95454cd56e5dede029b217f2d29caa36adc2d1829d61240f088849d"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(doc):
    return (json.dumps(doc, sort_keys=True, allow_nan=False, separators=(',',':'),
                       default=lambda x: x.tolist()) + '\n').encode('utf8')


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


@contextlib.contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f'.{os.getpid()}.partial')
    with temp.open('wb') as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def write(path, doc):
    with atomic(path) as f:
        f.write(encode(doc))


def save(path, array):
    with atomic(path) as f:
        np.save(f, array, allow_pickle=False)


def use_public_index_cache(cache):
    os.environ['SRSA_INDEX_CACHE'] = str(Path(cache).resolve()/'old-index')