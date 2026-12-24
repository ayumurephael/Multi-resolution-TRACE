"""Offline compiler for committed or pilot caches, with restartable shards."""
import collections
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from .. import data
from . import workers
from .prepare import configure, parser, pool_context, prepare
from .protocol import WIDTHS
from .replay import crop_step
from .storage import (PILOT, PARENT, RAW, SPLITS, digest, encode, read, require, sha, write)


def schedule(args,split,pilot):
    old = data.Corpus(args.release/split)
    plan = args.cache/'plans'/split
    records = read(args.private_root/'plans'/f'{split}.json')
    full = np.zeros(len(old),bool)
    early = np.zeros_like(full)
    parent_jobs = collections.defaultdict(list)
    crop_jobs = collections.defaultdict(list)
    stress = [i for i,r in enumerate(records) if r['N']==128 and r['T']==65536][:3]
    pilot_ids = set(stress)
    for seed in args.seeds if split=='train' else [17]:
        out = plan/str(seed)
        order = np.load(out/'order.npy',allow_pickle=False)
        full[order] = True
        if split=='train':
            pairs = np.load(out/'pairs.npy',allow_pickle=False)
            for step,_,pid,T,N,k,d in pairs.tolist():
                require((records[pid]['T'],records[pid]['N'])==(T,N),'pair/parent mismatch')
                parent_jobs[pid].append((seed,k,d))
            pilot_ids.update(pairs.reshape(-1,3,7)[PILOT-1,:,2].ravel().tolist())
            windows = order.reshape(-1,24)
            early[windows[PILOT-1].ravel()] = True
            early[np.load(plan/'stress.npy',allow_pickle=False)] = True
            for step,batch in enumerate(windows,1):
                crop_jobs[int(batch[crop_step(seed,step)])].append((seed,step))
        else:
            for step,index in enumerate(order,1):
                crop_jobs[int(index)].append((17,step))
    raw_jobs = []
    for offset,selected in enumerate((early,full&~early)):
        if offset==1 and pilot:
            continue
        rows = np.flatnonzero(selected)
        shards = old.table['shard'][rows]
        for group in np.split(rows,np.flatnonzero(np.diff(shards))+1) if len(rows) else []:
            key = int(old.table[group[0]]['shard'])*2+offset
            raw_jobs.append((key,[(int(i),crop_jobs.get(int(i),[])) for i in group]))
    raw_jobs.sort(key=lambda job:-int(old.table[job[1][0][0]]['n']))
    parents = sorted(pilot_ids) if pilot else range(len(records))
    parent_tasks = [(i,[(i,parent_jobs[i])]) for i in parents]
    parent_tasks.sort(key=lambda job:-records[job[0]]['N']*records[job[0]]['T'])
    return records,raw_jobs,parent_tasks,stress


def capacity():
    mem = (1<<50)
    if Path('/proc/meminfo').exists():
        line = next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        mem = int(line.split()[1])*1024
    limit = Path('/sys/fs/cgroup/memory.max')
    if limit.exists() and limit.read_text().strip().isdigit():
        mem = min(mem,int(limit.read_text())-int(limit.with_name('memory.current').read_text()))
    return mem


def peak_and_repeat(args,split,records,token,stress):
    results = []
    for _ in range(2):
        with pool_context().Pool(1,initializer=workers.initialize,initargs=(args,split,PARENT,records,token)) as pool:
            results.append(pool.apply(workers.parent_probe,(stress[0],)))
    a,b = results
    require(a['pid']!=b['pid'] and all(a[k]==b[k] for k in ('uid','x','y')), 'CPU replay differs')
    peak = max(r['rss_kb'] for r in results)*1024
    # Leave headroom for the foreground, caches and the separate GPU workers.
    bound = int((capacity()*.75 - ((args.gpu_workers+args.solver_workers)<<30)) / (1.4*peak))
    require(bound>0, 'insufficient RAM for even one parent worker')
    limit = min(args.workers,bound)
    write(args.private_root/PARENT/split/'peak.json',dict(samples=results,workers=limit))
    print('peak profile',results,'parent workers',limit,flush=True)
    return limit


def compile_split(args,split,pilot):
    start = time.monotonic()
    os.environ.setdefault('SSTER_GP_DEVICE','cuda')
    token = sha(encode(dict(version=1,identity=read(args.cache/'plans'/'identity.json'),
                            schedule=read(args.cache/'plans'/split/'schedules.json'),
                            plans=digest(args.private_root/'plans'/f'{split}.json'),
                            legacy_gp=os.environ['SSTER_GP_DEVICE'].split(':')[0])))
    records,raw,parents,stress = schedule(args,split,pilot)
    print('starting',split,'pilot',pilot,'legacy shards',len(raw),'parents',len(parents),flush=True)
    limit = peak_and_repeat(args,split,records,token,stress)
    # The parent process never initializes CUDA. Forked workers initialize their own device.
    raw_init = (args,split,RAW,None,token)
    if args.solver_workers:
        from .gp_pool import pool
        print('multiplexed replay',args.solver_workers,'CPU workers',args.gpu_workers,'CUDA servers',flush=True)
        launch = pool(args.solver_workers,args.gpu_workers,workers.initialize,raw_init)
    else:
        launch = pool_context().Pool(args.gpu_workers,initializer=workers.initialize,initargs=raw_init)
    with launch as gpu:
        with pool_context().Pool(limit,initializer=workers.initialize,
                                 initargs=(args,split,PARENT,records,token)) as cpu:
            old_iter = gpu.imap_unordered(workers.run,raw)
            parent_iter = cpu.imap_unordered(workers.run,parents)
            done = {RAW:0,PARENT:0}
            active = {RAW:old_iter,PARENT:parent_iter}
            next_log = time.monotonic()+30
            while active:
                if time.monotonic()>=next_log:
                    print(split,done,round(time.monotonic()-start,1),'s',flush=True)
                    next_log = time.monotonic()+30
                for kind in tuple(active):
                    try:
                        done[kind] += active[kind].next(timeout=.1)
                    except TimeoutError:
                        pass
                    except mp.TimeoutError:
                        pass
                    except StopIteration:
                        del active[kind]
                        print('finished',kind,done[kind],flush=True)
                        continue
                    else:
                        if done[kind]%(50 if pilot else 2500)==0:
                            print(split,done,round(time.monotonic()-start,1),'s',flush=True)
    from .publish import publish
    publish(args,split,pilot,token,raw,parents,stress)
    print('sealed',split,'pilot',pilot,round(time.monotonic()-start,1),'s',flush=True)


def main(argv=None):
    p = parser()
    p.add_argument('--gpu-workers', type=int, default=12)
    p.add_argument('--solver-workers', type=int, default=0,
                   help='Linux CPU clients sharing --gpu-workers CUDA factorization processes')
    args = configure(p.parse_args(argv))
    require(args.gpu_workers>=1 and args.solver_workers>=0,'worker count')
    if args.solver_workers:
        require(os.environ.get('SSTER_GP_DEVICE','cuda')=='cuda', 'expected SSTER_GP_DEVICE=cuda')
    if args.stage=='probe':
        from .probe import check
        return check(args.release,args.src)
    if args.stage=='prepare' or not (args.cache/'plans'/'identity.json').exists():
        prepare(args)
    if args.stage=='prepare':
        return
    frozen = read(args.private_root/'plans'/'ancestry.json')
    require(frozen['key']==read(args.cache/'plans'/'identity.json') and
            frozen['key']['protocol']==digest(Path(__file__).with_name('protocol.py')),
            'new protocol needs a new cache')
    for split in SPLITS if args.stage=='all' else ['train' if args.stage=='pilot' else args.stage]:
        require(frozen[split]==digest(args.private_root/'plans'/f'{split}.json'),'frozen parents changed')
        require(set(args.seeds)=={int(k) for k in read(args.cache/'plans'/'train'/'schedules.json')
                                  if k.isdigit()}, 'different seed union from --stage prepare')
        old = data.Corpus(args.release/split)
        require(frozen['key']['indexes'][split]==[old.meta['manifest_sha256'],old.meta['index_sha256']],
                'source changed')
        compile_split(args,split,args.stage=='pilot')