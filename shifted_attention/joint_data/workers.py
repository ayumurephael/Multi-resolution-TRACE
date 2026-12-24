"""Worker-side transactions. A receipt is installed only after all bytes verify."""
from collections import Counter
from contextlib import ExitStack
import multiprocessing as mp
import os
import platform
import tarfile
import traceback

import numpy as np

from .protocol import realize_parent
from .replay import export, side_bytes
from .storage import RAW, PARENT, atomic, digest, read, require, sha, write

_CTX = {}


def initialize(args, split, source, records, token):
    import torch
    from ..data import Corpus
    from sster_data import catalog
    device = 'cpu'
    if source==RAW:
        device = os.environ.get('SSTER_GP_DEVICE','cuda')
        if device=='cuda':
            device = f'cuda:{(mp.current_process()._identity[-1]-1)%torch.cuda.device_count()}'
        if device.startswith('cuda'):
            torch.cuda.set_device(device)
        _CTX['old'] = Corpus(args.release/split)
    os.environ['SSTER_GP_DEVICE'] = device
    _CTX.update(split=split, source=source, records=records, token=token, device=device,
                scales=read(args.release/'calibration.json')['scales'],
                directory=args.cache/source/split, private=args.private_root/source/split,
                env=dict(device=device,solver=catalog.__name__,torch=str(torch.__version__),
                         numpy=np.__version__,python=platform.python_version()))


def parent_output(ticket):
    r = _CTX['records'][ticket]
    uid,x,y,private = realize_parent(r,_CTX['split'],_CTX['scales'][r['family']])
    y_actual,y_known = y.astype(bool)
    require(x.shape==(r['T'],r['N']) and y.shape==(2,r['T']),'parent geometry')
    require((y_actual|y_known).all() and np.all(y<=1),'invalid parent target')
    private.update(uid=uid,plan=r)
    for event in private['events']:
        event['phase'] = [[(event['start']-64)%d,(event['stop']-64)%d] for d in (2,4,8,16,32,512)]
    tiles = y_actual.reshape(-1,512)
    supervision = y_known.reshape(-1,512)
    summary = dict(tiles=len(tiles),pure=int(tiles.all(1).sum()),point_count=len(y_actual),
                   positive=int(y_actual.sum()),known=int(y_known.sum()),
                   unsupervised=int((~supervision.any(1)).sum()),retries=private['retry'])
    private['summary'] = summary
    return x,y,private


def parent_probe(ticket):
    import resource
    x,y,info = parent_output(ticket)
    return dict(uid=info['uid'],x=sha(x),y=sha(y),pid=os.getpid(),
                rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def paths(public, private, shard):
    name = f'{shard:07d}'
    return (public/'arrays'/(name+'.f64'),public/'arrays'/(name+'.u8'),
            private/'records'/(name+'.json'),private/'receipts'/(name+'.json'))


def run(job):
    shard,items = job
    c = _CTX
    uid = ''
    try:
        x_path,y_path,private,receipt = paths(c['directory'],c['private'],shard)
        wanted = sha(repr(items).encode('ascii'))
        if receipt.exists():
            marker = read(receipt)
            require(marker['token']==c['token'] and marker['selection']==wanted,
                    f'shard identity changed {receipt}')
            require(marker['sha256']==[digest(p) for p in (x_path,y_path,private)],
                    f'cache damage {receipt}')
            return len(items)
        documents = []
        with ExitStack() as stack:
            if c['source']==RAW:
                tag = c['old'].meta['shards'][int(c['old'].table[items[0][0]]['shard'])]
                arc = stack.enter_context(tarfile.open(c['old'].split/'private'/tag.split('/')[-1],'r:'))
            xf = stack.enter_context(atomic(x_path))
            yf = stack.enter_context(atomic(y_path))
            for i,jobs in items:
                if c['source']==RAW:
                    uid = c['old'].table[i]['id'].decode()
                    x,pub,crops,audit = export(c['old'],i,arc,c['scales'],jobs,c['device'])
                    y = side_bytes(pub)
                else:
                    uid = f'parent {i}'
                    x,y,audit = parent_output(i)
                    uid = audit['uid']
                    crops = []
                    if jobs:
                        audit['scheduled'] = tile_stats(y,jobs,audit)
                values = memoryview(x).cast('B')
                labels = memoryview(y).cast('B')
                row = dict(uid=uid,version=c['source'],split=c['split'],T=x.shape[0],N=x.shape[1],
                           x_file='arrays/'+x_path.name,x_offset=xf.tell(),x_bytes=len(values),x_sha256=sha(values),
                           y_file='arrays/'+y_path.name,y_offset=yf.tell(),y_bytes=len(labels),y_sha256=sha(labels))
                if c['source']==RAW:
                    row.update(old_manifest_sha256=c['old'].meta['manifest_sha256'],old_index=i)
                else:
                    row.update(parent_id=i)
                xf.write(values)
                yf.write(labels)
                require(max(xf.tell(),yf.tell())<=1<<30,'shard too large')
                documents.append(dict(row=row,private=audit,crops=crops))
                del x,y,values,labels
        write(private,dict(env=c['env'],documents=documents))
        # A short write, corrupted bytes or missing sidecar must never produce a good receipt.
        with x_path.open('rb') as xf, y_path.open('rb') as yf:
            for item in documents:
                r = item['row']
                require(sha(xf.read(r['x_bytes']))==r['x_sha256'] and sha(yf.read(r['y_bytes']))==r['y_sha256'],
                        'array read-back failure')
        write(receipt,dict(token=c['token'],selection=wanted,sha256=[digest(p) for p in (x_path,y_path,private)]))
        return len(items)
    except Exception:
        write(c['private']/'failures'/f'{shard:07d}.json',dict(uid=uid,env=c['env'],token=c['token'],
                                                            trace=traceback.format_exc()))
        raise


def tile_stats(y,jobs,private):
    """Per-scheduled-pair diagnostics; results never affect the windows."""
    rows = {}
    for seed,k,d in jobs:
        t = k*512
        actual,known = y[:,t:t+512].astype(bool)
        assert len(actual)==512 and 512%d==0
        cells = known.reshape(-1,d)
        record = Counter(tiles=1,pure=int(actual.all()),point_count=512,positive=int(actual.sum()),
                         known=int(known.sum()),unsupervised=int(not known.any()),
                         cells=len(cells),empty_cells=int((~cells.any(1)).sum()))
        for ev in private['events']:
            a,b = ev['start']-64,ev['stop']-64
            if b-a<=512 and a<t+512 and b>t:
                record['short_intersections'] += 1
                record['short_midpoints'] += int(t <= (a+b-1)//2 < t+512)
                record['short_edges'] += int(t<=a<t+512)+int(t<=b-1<t+512)
                record['crossing'] += int(a//512!=(b-1)//512)
                record['aligned'] += int(a%d==0)
        key = f'{seed}:{d}'
        rows.setdefault(key,Counter()).update(record)
    return rows