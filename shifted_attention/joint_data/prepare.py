"""Identity, ancestral separation, frozen task schedules and storage preflight."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from .. import data
from ..replacement_sampling import replacement_order
from .protocol import WIDTHS, LENGTHS, FAMILIES, REV, make_plan, produce
from .storage import (INT, SPLITS, TRAIN_SHA17, digest, read, require, save, sha,
                      use_public_index_cache, write)


def parser():
    p = argparse.ArgumentParser()
    for name in ('src', 'release', 'cache'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--private-root', type=Path)
    p.add_argument('--stage', choices=('prepare','probe','pilot','train','validation','test','all'), default='prepare')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--extra-seeds', nargs='*', type=int, default=[])
    return p


def configure(args):
    require(__debug__, 'do not run the compiler under python -O')
    require(args.workers>=1, 'workers')
    args.release, args.src, args.cache = [p.resolve() for p in (args.release,args.src,args.cache)]
    args.private_root = (args.private_root or args.cache.with_name(args.cache.name+'-audit')).resolve()
    require(not any(a.is_relative_to(b) or b.is_relative_to(a)
                    for a,b in ((args.private_root,args.cache),(args.release,args.cache),
                                (args.private_root,args.release))), 'use disjoint public, private and old roots')
    args.seeds = list(dict.fromkeys([args.seed]+args.extra_seeds))
    sys.path.insert(0, str(args.src))
    use_public_index_cache(args.cache)
    args.cache.mkdir(parents=True, exist_ok=True)
    args.private_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(args.private_root/'numba'))
    from sster_data import release
    require(Path(release.__file__).resolve().parent.parent==args.src, 'wrong sster_data import path')
    require(release.source_hash() == data.GENERATOR_PACKAGE, 'generator source mismatch')
    require(data.production_edition(args.release) == data.REPLACEMENT_EDITION, 'require replacement-2016k-v2')
    require(release.edition(args.release/'train') == data.REPLACEMENT_EDITION, 'train binding')
    require(read(args.release/'train/build/training-edition.json')['source_sha256']==data.GENERATOR_PACKAGE,
            'source binding')
    return args


def pool_context():
    return mp.get_context('fork' if 'fork' in mp.get_all_start_methods() else 'spawn')


def _old_index(path):
    data.build_index(path)
    old = data.Corpus(path)
    return old.meta['manifest_sha256'], old.meta['index_sha256']


def schedules(args, split, old):
    folder = args.cache/'plans'/split
    selected = np.zeros(len(old),dtype=bool)
    report = {}
    for seed in args.seeds if split=='train' else [17]:
        out = folder/str(seed)
        if split=='train':
            order = replacement_order(old.table,seed,720_000,0)[:720_000].astype(INT)
            pairs = produce(seed)
            require(len(np.unique(order)) == 720_000 and set(np.bincount(pairs[:,2]))=={10,11},
                    'non-unique sample or parent count')
            ids = old.table['id'][order]
            prefix = sha(b''.join(bytes(uid)+b'\n' for uid in ids))
            if seed == 17:
                require(sha(order.astype('<u4').tobytes())==TRAIN_SHA17,'original u32 indices mismatch')
                require(prefix=='02968b53ef27f302618368a5b890c1234496e8d9c4563dbf7e1dcd0aecfaee0a',
                        f'original ordered IDs mismatch {prefix}')
            save(out/'pairs.npy',pairs)
            report[str(seed)] = dict(ordered_ids=prefix,pairs=sha(pairs.tobytes()))
        else:
            order = data.validation_halves(old.table)[0] if split=='validation' else np.arange(len(old))
            order = order[np.argsort(old.table['id'][order],kind='stable')].astype(INT)
            report[str(seed)] = {}
        selected[order] = True
        save(out/'order.npy',order)
        report[str(seed)].update(order=sha(order.tobytes()),count=len(order))
    if split == 'train':
        stress = []
        for i in np.flatnonzero(selected & (old.table['n']==128) & (old.table['t']==8192)):
            if bool(old[int(i)]['observed'].numpy().all()):
                stress.append(int(i))
                if len(stress)==24:
                    break
        require(len(stress)==24, 'need 24 complete maximum-size stress records')
        save(folder/'stress.npy', np.asarray(stress, dtype=INT))
    size = int(8*np.dot(old.table['n'][selected].astype(INT),old.table['t'][selected].astype(INT)))
    report.update(selected=int(selected.sum()),bytes=size)
    write(folder/'schedules.json',report)
    print(split,report,flush=True)
    return size


def frozen_parents(args, old_max, pool):
    from sster_data import ancestry, scm
    cal = read(args.release/'calibration.json')
    require(max(old_max,max(row[2] for row in cal['jobs'])) < 1_500_000_000,
            'parent namespace not isolated')
    require(all(np.isfinite(cal['scales'][f]) and cal['scales'][f]>0 for f in FAMILIES), 'calibration')
    seen = set()
    total = 0
    for split in SPLITS:
        per = 60 if split=='train' else 10
        records = make_plan(split,scm.rng_for)
        dest = args.private_root/'plans'/f'{split}.json'
        roster = {n:ancestry.resolve(split,n,FAMILIES,5*per,pool=pool,
                                    candidate_floor=1_500_000_000) for n in WIDTHS}
        for row in records:
            n,f = row['N'],row['family']
            pos = LENGTHS.index(row['T'])*per+row['slot']
            a = int(roster[n][f].ids[pos])
            require((n,f,a) not in seen and a>=1_500_000_000,'ancestor collision')
            seen.add((n,f,a))
            row['ancestor'] = a
            total += row['T'] * (8*n+2)
        write(dest,records)
        print('ancestry',split,len(records),digest(dest),flush=True)
    require(len(seen)==11200 and total==81_473_044_480,'parent count / size mismatch')
    return total


def prepare(args):
    from sster_data import replacement_plan as rp
    print('preflight',args.stage,args.workers,args.seeds,flush=True)
    audit = read(args.release/'train/audit.json')
    for n in WIDTHS:
        path = args.release/'train/build'/f'plan-{n}.npy'
        require(digest(rp.binding(path)) == audit['selection_sha256'][str(n)] and
                read(rp.binding(path))==rp._manifest(path,n), f'train plan {n}')
    with pool_context().Pool(min(args.workers,3)) as pool:
        binding = dict(zip(SPLITS,pool.map(_old_index,[args.release/s for s in SPLITS])))
    print('verified',binding,flush=True)
    old = {s:data.Corpus(args.release/s) for s in SPLITS}
    max_id = max(int(o.table['ancestor'].max()) for o in old.values())
    plans = args.private_root/'plans'
    key = dict(generator=REV, package=data.GENERATOR_PACKAGE,calibration=data.FROZEN_CALIBRATION,
               indexes={s:list(b) for s,b in binding.items()},protocol=digest(Path(__file__).with_name('protocol.py')))
    if (plans/'ancestry.json').exists():
        frozen = read(plans/'ancestry.json')
        require(key==frozen['key'] and all(digest(plans/f'{s}.json')==frozen[s] for s in SPLITS),
                'identity changed; use a fresh output root')
        parent_size = frozen['bytes']
    else:
        with pool_context().Pool(min(args.workers,64)) as pool:
            parent_size = frozen_parents(args,max_id,pool)
        write(plans/'ancestry.json',dict(key=key,bytes=parent_size,
                                        **{s:digest(plans/f'{s}.json') for s in SPLITS}))
    total = parent_size + sum(schedules(args,s,old[s]) for s in SPLITS)
    print('total input and parent-target bytes',total,flush=True)
    require(shutil.disk_usage(args.cache).free > total + (5<<30) or
            (args.cache/'plans'/'identity.json').is_file(),'insufficient capacity')
    write(args.cache/'plans'/'identity.json',key)


if __name__=='__main__':
    prepare(configure(parser().parse_args()))
