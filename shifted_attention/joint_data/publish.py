"""Audited manifests and typed public indexes. No private data in the reader."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import time
import numpy as np

from ..data import Corpus, GENERATOR_PACKAGE
from .storage import (PARENT, RAW, CROPS, INDEX, CROP_INDEX, atomic, encode, require, sha, digest, read,
                      write, save)
from .workers import paths


def _builder():
    return {p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))
            if p.name not in ('reader.py','probe.py')}


def _docs(args, split, kind, jobs, token):
    for shard,items in sorted(jobs):
        _,_,private,receipt = paths(args.cache/kind/split,args.private_root/kind/split,shard)
        r = read(receipt)
        require(r['token']==token and r['selection']==sha(repr(items).encode('ascii')) and
                r['sha256'][2]==digest(private), f'damaged receipt {receipt}')
        documents = read(private)['documents']
        require(len(documents)==len(items),'lost records')
        for item, (i,_) in zip(documents,items):
            yield shard, i, item


def _finish(folder,prefix,token,index,stats,files,kind):
    save(folder/(prefix+'index.npy'),index)
    public = [prefix+'manifest.jsonl',prefix+'index.npy'] + files
    hashes = {name:digest(folder/name) for name in public}
    audit = dict(source=GENERATOR_PACKAGE,builder=_builder(),version=kind,token=token,
                 summary=stats,sha256=hashes)
    path = folder/(prefix+'audit.json')
    write(path,audit)
    return dict(version=kind,token=token,audit_sha256=digest(path))


def _seal_parent(args,split,prefix,token,parents,stress,seen):
    folder = args.cache/PARENT/split
    n = 8400 if split=='train' else 1400
    index = np.zeros(n,dtype=INDEX)
    index['shard'] = -1
    strata, tiles = defaultdict(Counter),defaultdict(Counter)
    templates,phase = Counter(),Counter()
    health, modes, sources = Counter(),Counter(),Counter()
    data_sha = __import__('hashlib').sha256()
    with atomic(folder/(prefix+'manifest.jsonl')) as stream:
        for shard,i,item in _docs(args,split,PARENT,parents,token):
            row,a = item['row'],item['private']
            uid = row['uid']
            require(uid not in seen and row['parent_id']==i and index[i]['shard']==-1,
                    'duplicate parent or misordered record')
            seen.add(uid)
            index[i] = uid,shard,row['T'],row['N'],row['x_offset'],row['y_offset'],-1
            key = ':'.join(str(a['plan'][k]) for k in ('T','N','family'))
            modes[a['plan']['mode']] += 1
            sources[a['plan']['K']] += 1
            if not a['plan']['K']:
                health[key] += 1
            for e in a['events']:
                templates[e['kind']] += 1
                for d,ab in zip((2,4,8,16,32,512),e['phase']):
                    for tag,value in zip(('start','stop'),ab):
                        phase[f'{d}:{tag}:{value}'] += 1
            strata[key].update(a['summary'])
            strata[key]['scenes'] += 1
            for rate,stats in a.get('scheduled',{}).items():
                tiles[key+':'+rate].update(stats)
            stream.write(encode(row))
            data_sha.update(bytes.fromhex(row['x_sha256'])+bytes.fromhex(row['y_sha256']))
    stats = dict(parents=len(parents),bytes=int(np.sum(index['T']*(index['N']*8+2))),
                 stress=stress,ordered_array_sha256=data_sha.hexdigest())
    if not prefix:
        m = 6 if split=='train' else 1
        require(np.all(index['shard']>=0) and len(strata)==140 and len(health)==140 and
                set(health.values())=={2*m} and all(v['scenes']==10*m for v in strata.values()) and
                modes==dict(healthy=280*m,process=560*m,observation=448*m,mixed=112*m) and
                max(sources[k] for k in range(1,7))-min(sources[k] for k in range(1,7))<=1,
                'incomplete parent strata')
        if split=='train':
            require(sum(x['tiles'] for x in tiles.values())==90000*len(args.seeds),'scheduled pair coverage')
    write(args.private_root/PARENT/split/(prefix+'diagnostics.json'),
          dict(cells=strata,scheduled=tiles,templates=templates,phases=phase,
               mode=modes,sources=sources,health=health))
    return _finish(folder,prefix,token,index,stats,[],PARENT)


def _seal_raw(args,split,prefix,token,raw,seen):
    old = Corpus(args.release/split)
    plan = args.cache/'plans'/split
    folder = args.cache/RAW/split
    seed_list = args.seeds if split=='train' else [17]
    schedules = read(plan/'schedules.json')
    index = np.zeros(len(old),dtype=INDEX)
    index['shard'] = -1
    n = (30_000 if split=='train' else schedules['selected'])
    crops = np.zeros((len(seed_list),n),dtype=CROP_INDEX)
    stats = {s:Counter() for s in seed_list}
    sizes = defaultdict(Counter)
    raw_bytes = 0
    data_sha = __import__('hashlib').sha256()
    with atomic(folder/(prefix+'manifest.jsonl')) as stream:
        for shard,i,item in _docs(args,split,RAW,raw,token):
            row = item['row']
            uid = row['uid']
            require(uid not in seen and i==row['old_index'] and old.table[i]['id']==uid.encode() and
                    index[i]['shard']==-1,'duplicate UID or legacy index mismatch')
            seen.add(uid)
            index[i] = uid,shard,row['T'],row['N'],row['x_offset'],row['y_offset'],i
            raw_bytes += row['x_bytes']
            stream.write(encode(row))
            data_sha.update(bytes.fromhex(row['x_sha256'])+bytes.fromhex(row['y_sha256']))
            for rec in item['crops']:
                seed,step = rec['seed'],rec['step']
                target = crops[seed_list.index(seed),step-1]
                require(target['step']==0 and rec['uid']==uid,'duplicate crop or source mismatch')
                for key in CROP_INDEX.names:
                    if key in ('R_crop','K_crop'):
                        target[key][:row['N']] = rec[key]
                    else:
                        target[key] = rec[key]
                known = int(sum(rec['K_crop']))
                detail = dict(samples=1,valid_patches=rec['valid_patches'],
                              observed_channels=rec['valid_count'],reference_channels=rec['reference_count'],
                              known_channels=known,no_supervision=int(known==0),
                              supervised_single_patch=int(known>0 and rec['valid_patches']==1 and
                                                          rec['valid_count']>1))
                stats[seed].update(detail)
                sizes[f"{seed}:{rec['end']-rec['begin']}"].update(detail)
    if not prefix:
        require(int((index['shard']>=0).sum())==schedules['selected'] and raw_bytes==schedules['bytes'],
                'raw inventory mismatch')
        require(np.all(crops['step']>0),'missing short examples')
        if split=='train':
            require(all(c['supervised_single_patch']>=100 for c in stats.values()),
                    'insufficient supervised single-patch coverage')
    crop_dir = args.cache/CROPS/split
    with atomic(crop_dir/(prefix+'manifest.jsonl')) as stream:
        for row in crops.reshape(-1):
            if row['step']:
                stream.write(encode(dict(uid=row['uid'].decode(),
                                         **{k:int(row[k]) for k in CROP_INDEX.names[1:-2]})))
    count = int((index['shard']>=0).sum())
    raw_marker = _finish(folder,prefix,token,index,dict(count=count,x_bytes=raw_bytes,
                        ordered_array_sha256=data_sha.hexdigest()),[],RAW)
    crop_marker = _finish(crop_dir,prefix,token,crops,dict(seeds=seed_list,stats=stats,
                                                          lengths=sizes),[],CROPS)
    return raw_marker,crop_marker


def publish(args,split,pilot,token,raw,parents,stress):
    prefix = 'pilot.' if pilot else ''
    marker = '_PILOT' if pilot else '_SUCCESS'
    seen = set()
    p = _seal_parent(args,split,prefix,token,parents,stress,seen)
    r,c = _seal_raw(args,split,prefix,token,raw,seen)
    for receipt in (p,r,c):
        write(args.cache/receipt['version']/split/marker,receipt)
    plan = args.cache/'plans'/split
    freeze = {x.relative_to(plan).as_posix():digest(x) for x in plan.rglob('*.npy')}
    freeze['schedules.json'] = digest(plan/'schedules.json')
    write(plan/marker,dict(split=split,pilot=pilot,token=token,sha256=freeze,
                           parts={row['version']:row for row in (p,r,c)}))