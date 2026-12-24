"""Protocol invariants and an end-to-end synthetic release transaction."""
import hashlib
import itertools
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shifted_attention.joint_data import JointData, protocol, replay, workers
from shifted_attention.joint_data import publish, reader
from shifted_attention.joint_data.storage import (RAW,PARENT,INDEX,sha,save,write,read)


def _rng(*parts):
    text = '|'.join(map(str,('sster-direct-state-20261125-v1',*parts)))
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:16],'big')
    return np.random.default_rng(seed)


def test_plans():
    pairs = protocol.produce(17)
    assert sha(pairs)== 'b3c2ed67d6190b289931b00a7b20462c88da1546719f29b0c82380c3a7ec0b59'
    assert set(np.bincount(pairs[:,2]))=={10,11}
    for split,m in [('train',6),('validation',1),('test',1)]:
        rows = protocol.make_plan(split,_rng)
        assert len(rows)==1400*m
        assert [sum(r['mode']==k for r in rows) for k in
                ('healthy','process','observation','mixed')]==[280*m,560*m,448*m,112*m]
        assert all(r['K']<=min(6,r['N']) and not (r['mode']=='mixed' and r['K']<2) for r in rows)
        if split=='train':
            for _,_,i,T,N,k,d in pairs:
                assert (T,N)==(rows[i]['T'],rows[i]['N'])
                l = min(T//d,2048)
                s = max(0,min(512*(k//d)-768,T//d-l))
                assert s*d<=512*k and (s+l)*d>=512*(k+1)
    assert INDEX['T'].itemsize==8


def test_short_label_cases():
    for old_r,old_k,E,O,d,effect,wit in itertools.product([False,True],repeat=7):
        def a(t):
            return np.asarray([t],bool)
        r,k = protocol.targets(np.array([0]),a(d)[:,None],a(effect),a(O)[:,None],a(wit)[:,None],
                               a(old_r),a(old_k),a(E),0,1)
        assert r.item()==d
        assert k.item()==(old_k and E and O and ((d and wit) or (not d and not effect and not old_r)))
    idx = np.array([3,4,7,9,10])
    D = np.zeros((11,4),bool)
    D[6,0]=D[7,1]=True
    Y = D.any(-1)
    obs = np.ones((5,4),bool)
    r,k = protocol.targets(idx,D,Y,obs,obs,D.any(0),np.ones(4,bool),np.ones(4,bool),0,3)
    assert r.tolist()==[True,True,False,False] and k.tolist()==[False,True,True,True]
    for step in range(1,1001):
        j,s,e=protocol.sample(17,step,[(idx,D)]*24)
        assert j==replay.crop_step(17,step) and 0<=s<=2<e<=5


def _example():
    x = np.zeros((7,2))
    x[4:,0] = 1e3
    direct = x>0
    observed = np.ones((3,2),bool)
    observed[1,0] = False
    pub = dict(time=np.array([0.,1.,3.]),observed=observed,values=np.array([[0,0],[0,30],[0,30]],'f4'),
               channel_valid=np.ones(2,bool),R=np.array([False,True]),R_known=np.ones(2,bool),
               E=np.ones(2,bool),Y=np.array([False,True,True]),Y_known=np.ones(3,bool))
    meta = dict(w=4,crop_start=3,relative_time=True,prefix_center=[0,0],prefix_scale=[1,1])
    tr = dict(reading=x,normal=x*0,y=direct.any(1),direct=direct)
    return pub,meta,tr


def test_replay_uses_physical_clock_and_unclipped_values():
    pub,m,tr = _example()
    x,idx,d,v = replay.physical_inputs(m,pub,tr,[1,0])
    assert x.dtype==np.float64 and x[2,1]==1000. and idx.tolist()==[3,4,6]
    assert v.sum()==2 and d[5,1]
    pub['R'][0] = True
    with pytest.raises(ValueError):
        replay.physical_inputs(m,pub,tr,[1,0])


def test_transaction_roundtrip(tmp_path, monkeypatch):
    args = SimpleNamespace(cache=tmp_path/'cache',release=tmp_path/'old',
                           private_root=tmp_path/'private',seeds=[17])
    first = '0'*32
    second = '1'*32
    db = np.array([(first.encode(),0)],dtype=[('id','S32'),('shard','i4')])

    class Old:
        split = args.release/'train'
        table = db
        meta = dict(shards=['shards/f.tar'],manifest_sha256='a',index_sha256='b')

        def __init__(self,*a):
            pass

        def __len__(self):
            return 1

    monkeypatch.setattr(publish,'Corpus',Old)
    monkeypatch.setattr(reader,'Corpus',Old)
    monkeypatch.setattr(reader,'production_edition',lambda *_:reader.REPLACEMENT_EDITION)
    monkeypatch.setenv('SRSA_INDEX_CACHE',str(args.cache))
    pub,m,tr = _example()
    x,idx,d,v = replay.physical_inputs(m,pub,tr,[1,0])
    crops = replay.crop_labels(0,first,[(17,1)],pub,idx,d,v,tr['y'])
    monkeypatch.setattr(workers,'export',lambda *a: (x,pub,crops,dict(uid=first)))
    px = np.arange(65536,dtype='<f8').reshape(-1,1)
    py = np.stack([px[:,0]%2,np.ones(65536)]).astype('u1')
    monkeypatch.setattr(workers,'parent_output',lambda i:(px,py,dict(uid=second,events=[],summary={},
                                   plan=dict(T=65536,N=1,family='linear',mode='process',K=1))))
    (Old.split/'private').mkdir(parents=True)
    with workers.tarfile.open(Old.split/'private/f.tar','w'):
        pass
    item = (0,[(0,[])])
    for source in (RAW,PARENT):
        monkeypatch.setattr(workers,'_CTX',dict(directory=args.cache/source/'train',old=Old(),
                            private=args.private_root/source/'train',env={},scales={},
                            token='unit',device='cpu',source=source,split='train'))
        assert workers.run(item)==workers.run(item)==1
    plan = args.cache/'plans/train'
    save(plan/'stress.npy',np.array([0]))
    save(plan/'17/order.npy',np.array([0]))
    save(plan/'17/pairs.npy',protocol.produce())
    write(plan/'schedules.json',{})
    write(plan.parent/'identity.json',dict(indexes=dict(train=['a','b'])))
    publish.publish(args,'train',True,'unit',[item],[item],[0])
    ds = JointData(args.release,args.cache,pilot=True)
    assert np.array_equal(ds[0]['values'],x)
    assert ds[0]['values'].dtype==torch.float64
    for key in pub:
        if key!='values':
            assert np.array_equal(ds[0][key],pub[key])
    short = ds.short(1)
    assert short['time'][0]==0 and len(short['reference'])==crops[0]['begin']
    tail = ds.parent(0,65530,65536,target=(65534,65536))
    assert tail['values'][-1,0]==65535 and tail['Y'].tolist()==[False,True]
    lazy = ds.parent_lazy(0)
    assert torch.equal(lazy['values'][-6:],tail['values'])
    lazy['values'][-1,0] = -9.
    lazy['Y'][-1] = False
    assert ds.parent_lazy(0)['values'][-1,0]==65535 and ds.parent_lazy(0)['Y'][-1]
    assert ds.pairs.shape==(30000,3,5)
    with pytest.raises(KeyError):
        ds.short(2)
    with pytest.raises(FileNotFoundError):
        JointData(args.release,args.cache)
    write(plan/'schedules.json',dict(invalid=True))
    with pytest.raises(ValueError):
        JointData(args.release,args.cache,pilot=True)


def test_true_solver_optional(monkeypatch):
    path = os.getenv('SSTER_DATA_SRC')
    if not path:
        pytest.skip('set SSTER_DATA_SRC to the pinned Data-Generator checkout')
    monkeypatch.syspath_prepend(path)
    monkeypatch.setenv('SSTER_GP_DEVICE','cpu')
    from sster_data import scm
    rows = protocol.make_plan('train',scm.rng_for)
    for mode in ('mixed','healthy','process','observation'):
        row = next(r for r in rows if r['N']==4 and r['T']==2048 and r['mode']==mode)
        row['ancestor'] = scm.reserved_ancestors('train',4,row['family'],60,1_500_000_000)[row['slot']]
        uid,x,y,a = protocol.realize_parent(row,'train',1.)
        uid2,x2,y2,b = protocol.realize_parent(row,'train',1.)
        assert uid==uid2 and np.array_equal(x,x2) and np.array_equal(y,y2)
        assert y.shape==(2,2048) and x.dtype==np.float64
        assert mode!='healthy' or not y[0].any()