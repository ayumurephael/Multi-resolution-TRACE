"""Time exact GPU factorization with and without multiplexing on pilot records."""
from argparse import ArgumentParser
import collections
import multiprocessing as mp
from pathlib import Path
import os
import time
import numpy as np

from . import gp_pool
from .storage import read, sha, require, RAW


def verify(rec):
    from sster_data import replacement_plan as rp, episodes
    path,serial,meta,expected = rec
    ep = rp.episode_at(path,meta['N'],serial)
    require(meta['id']==ep.id,'different pilot ticket')
    inp,_,_,tr = episodes.realize(ep,meta['scale'],meta['retry'],audit=True)
    idx = inp['time'].astype('i8')+(meta['crop_start'] if meta.get('relative_time') else 0)
    order = np.argsort(meta['physical_to_exported'])
    raw = np.ascontiguousarray(np.where(inp['observed'],tr['reading'][idx],0.)[:,order],dtype='<f8')
    require(sha(raw)==expected, f'GP changed {ep.id}')
    return ep.id


def main():
    parser = ArgumentParser()
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--clients',type=int,default=8)
    parser.add_argument('--take',type=int,default=12)
    args = parser.parse_args()
    root = args.cache.with_name(args.cache.name+'-audit')/RAW/'train'/'records'
    jobs = []
    counts = collections.Counter()
    for p in sorted(root.glob('*.json'),reverse=True):
        if int(p.stem)%2:
            continue
        n = (1,4,8,16,32,64,128)[int(p.stem)//18000]
        if n not in (1,8,32,128) or counts[n]>=args.take:
            continue
        for doc in read(p)['documents']:
            if counts[n]>=args.take:
                break
            m = doc['private']
            jobs.append((args.release/'train'/'build'/f'plan-{n}.npy',m['serial'],m['meta'],
                         doc['row']['x_sha256']))
            counts[n] += 1
    print('pilot',counts,flush=True)
    os.environ['SSTER_GP_DEVICE'] = 'cuda:0'
    for label in ('native','multiplex'):
        c = args.clients if label=='multiplex' else 1
        with (gp_pool.pool(c,1) if c>1 else mp.get_context('fork').Pool(1)) as pool:
            pool.map(verify,jobs[:c],chunksize=1)
            tick = time.perf_counter()
            ids = pool.map(verify,jobs,chunksize=1)
            print(label,len(ids),time.perf_counter()-tick,'s all values exact',flush=True)


if __name__=='__main__':
    main()