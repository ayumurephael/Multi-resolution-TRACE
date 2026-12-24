"""Trusted offline replay. This module is not imported by training workers."""
import json
import tarfile
from functools import lru_cache

import numpy as np

from .protocol import sample, targets
from .storage import require, sha


def crop_step(seed, step):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([5968,seed,step])))
    return int(rng.integers(24))


def physical_inputs(m, pub, tr, order):
    t = pub['time']
    require(np.isfinite(t).all() and np.array_equal(t, t.astype('i8')), 'noninteger clock')
    idx = t.astype('i8') + (int(m['crop_start']) if m.get('relative_time') else 0)
    require(idx[0]==m['crop_start'] and idx[-1]==idx[0]+m['w']-1 and
            np.all(np.diff(idx)>0), 'crop clock mismatch')
    mask = pub['observed'] & pub['channel_valid'][None,:]
    raw = np.ascontiguousarray(np.where(mask, tr['reading'][idx][:,order], 0.), dtype='<f8')
    require(raw.shape==mask.shape and np.isfinite(raw).all(),'invalid physical readings')
    normal = np.clip((tr['normal'][idx]-np.asarray(m['prefix_center']))/
                     np.asarray(m['prefix_scale']),-30,30).astype('f4').astype('f8')[:,order]
    visible = mask & (np.abs(pub['values'].astype('f8')-normal)>1e-5)
    direct = tr['direct'][:,order]
    roots = direct[idx[0]:idx[-1]+1].any(0)
    witness = (visible & direct[idx]).any(0)
    known = (~roots | witness) if not roots.any() or witness.any() else np.zeros_like(roots)
    require(np.array_equal(roots,pub['R']) and np.array_equal(known,pub['R_known']) and
            np.array_equal(pub['E'],pub['channel_valid']) and np.array_equal(tr['y'][idx],pub['Y']),
            'legacy root/visibility labels')
    return raw, idx, direct, visible


def crop_labels(i, uid, jobs, pub, idx, direct, visible, y):
    out = []
    for seed, step in jobs:
        _, s,e = sample(seed,step,[(idx,direct)]*24)
        root,known = targets(idx,direct,y,pub['observed'],visible,pub['R'],pub['R_known'],pub['E'],s,e)
        require(not np.any(known & ~(pub['R_known']&pub['E'])),'crop supervision exceeded original')
        observed = pub['observed'][s:e]
        p = np.logical_or.reduceat(observed,np.arange(0,e-s,8),axis=0)
        valid = p.any(0)
        b = max(0,s-512)
        ref = pub['observed'][b:s].any(0)
        out.append(dict(seed=seed,step=step,uid=uid,old_index=i,begin=s,end=e,ref_begin=b,ref_end=s,
                        R_crop=root,K_crop=known,reference_count=int((ref & valid).sum()),
                        valid_count=int(valid.sum()),valid_patches=int(p.any(1).sum())))
    return out


@lru_cache(maxsize=14)
def _table(path):
    return np.load(path,mmap_mode='r',allow_pickle=False)


def ticket(split_path, m, serial, scales):
    from sster_data import episodes, replacement_plan as rp, planning, replay
    n = m['N']
    plan = split_path/'build'/f'plan-{n}.npy'
    episodes.require_frozen_seasons(m,m['retry'])
    if split_path.name=='train':
        require(serial==m['ticket_serial'] and m['training_edition']==rp.EDITION,'ticket binding')
        ep = rp.episode_at(plan,n,serial)
    else:
        ep = planning.Episode(m['split'],n,m['family'],m['ancestor'],m['episode'],m['K'],
                              m['mode'],tuple(m['focal']) if m['focal'] else None,m['smoke'])
        require(ep==planning.Episode(split_path.name,n,*planning.encode(*_table(plan)[serial]),smoke=False),
                'held-out ticket mismatch')
        replay.verify_ancestor(split_path,ep)
    require(ep.id==m['id'] and ep.family==m['family'] and m['scale']==scales[ep.family] and
            m['split']==split_path.name and ep.ancestor==m['ancestor'] and ep.episode==m['episode'] and
            ep.k==m['K'] and ep.mode==m['mode'] and not m['smoke'], 'replay ticket mismatch')
    inverse = np.asarray(m['physical_to_exported'])
    order = np.argsort(inverse)
    require(np.array_equal(inverse[order],np.arange(n)) and
            np.array_equal(order,_table(split_path/'build'/f'order-{n}.npy')[serial]),'channel permutation')
    return ep,order


def metadata(archive, uid):
    raw = archive.extractfile(uid+'.replay.json').read()
    index = json.load(archive.extractfile(uid+'.index.json'))
    require(index['sample_id']==uid and sha(raw)==index['private_replay']['sha256'],'private receipt')
    return json.loads(raw)


def export(old, i, archive, scales, jobs, backend):
    from sster_data import episodes
    rec = old.table[i]
    uid = rec['id'].decode()
    tag = old.meta['shards'][int(rec['shard'])]
    m = metadata(archive,uid)
    serial = i % (288000 if old.split.name=='train' else 48000)
    # Archives are contiguous within a fixed-width block. Check against the ID below.
    ep,order = ticket(old.split, m, serial, scales)
    require(ep.id==uid and str(m['id'])==uid, 'public ID mismatch')
    pub = {k:v.numpy() for k,v in old[i].items() if k!='index'}
    inp,tgt,_,tr = episodes.realize(ep,m['scale'],m['retry'],audit=True)
    for key,a in {**inp,**tgt}.items():
        value = a if key in ('time','Y','Y_known') else a[...,order]
        require(value.dtype==pub[key].dtype and np.array_equal(value,pub[key]),
                f'{uid} public {key} differs using {backend}')
    raw,idx,direct,visible = physical_inputs(m,pub,tr,order)
    crops = crop_labels(i,uid,jobs,pub,idx,direct,visible,tr['y'])
    intervals = [[e['start'],e['stop'],int(e['sensor'])] for e in m['events']]
    require(all(direct[a:b,s].all() for a,b,s in intervals),'invalid direct intervention')
    audit = dict(uid=uid,direct=intervals,source=tag,serial=serial,meta=m,backend=backend)
    return raw,pub,crops,audit


def side_bytes(public):
    """Exact copies of canonical public observations, clocks and labels."""
    keys = ('observed','time','channel_valid','Y','Y_known','R','R_known','E')
    return b''.join(np.ascontiguousarray(public[k],dtype='<f8' if k=='time' else '?').tobytes() for k in keys)
