"""Read-only typed MR-TRACE samples. No dependency on sster_data or private files."""
from collections import OrderedDict
import os
from pathlib import Path

import numpy as np
import torch

from ..data import Corpus, production_edition, REPLACEMENT_EDITION
from .storage import (RAW, PARENT, CROPS, PARTS, INDEX, CROP_INDEX, digest, read,
                      require, use_public_index_cache)


def _checked_index(folder,prefix,marker,contract,dtype):
    receipt = read(folder/marker)
    audit_path = folder/(prefix+'audit.json')
    require(receipt==contract['parts'][folder.parent.name] and receipt['token']==contract['token']
            and digest(audit_path)==receipt['audit_sha256'],'invalid release marker')
    audit = read(audit_path)
    require(audit['token']==contract['token'] and audit['version']==receipt['version'],'different data release')
    path = folder/(prefix+'index.npy')
    require(digest(path)==audit['sha256'][path.name],'index checksum')
    array = np.load(path,mmap_mode='r',allow_pickle=False)
    require(array.dtype==dtype,'index schema')
    return array,audit['summary']


def _side(buffer,offset,t,n):
    result = {}
    for key,shape in [('observed',(t,n)),('time',(t,)),('channel_valid',(n,)),('Y',(t,)),
                      ('Y_known',(t,)),('R',(n,)),('R_known',(n,)),('E',(n,))]:
        a = np.ndarray(shape,dtype='<f8' if key=='time' else '?',buffer=buffer,offset=offset)
        offset += a.nbytes
        result[key] = torch.from_numpy(a.copy())
    return result


class JointData:
    """Address by the original ID index. Iterate ds.order, never range(len(ds))."""

    def __init__(self,release_root,cache_root,split='train',seed=17,pilot=False):
        require(split in ('train','validation','test') and (not pilot or split=='train'),'split')
        self._args = release_root,cache_root,split,seed,pilot
        self.split = split
        self.cache = Path(cache_root)
        self.seed = seed if split=='train' else 17
        self.pilot = pilot
        use_public_index_cache(self.cache)
        require(production_edition(release_root)==REPLACEMENT_EDITION,'unrecognized source corpus')
        old = Corpus(Path(release_root)/split)
        self.table = old.table
        self.meta = old.meta
        self._handles = OrderedDict()
        self._pid = os.getpid()
        self._folders = {name:self.cache/name/split for name in PARTS}
        plan = self.cache/'plans'/split
        marker,prefix = ('_PILOT','pilot.') if pilot else ('_SUCCESS','')
        contract = read(plan/marker)
        self.fingerprint = digest(plan/marker)
        self.hashes = {k:v['audit_sha256'] for k,v in contract['parts'].items()}
        self.hashes['schedule'] = self.fingerprint
        require(contract['pilot']==pilot and contract['split']==split and
                all(digest(plan/k)==v for k,v in contract['sha256'].items()),'schedule checksum')
        key = read(plan.parent/'identity.json')
        require([old.meta['manifest_sha256'],old.meta['index_sha256']]==key['indexes'][split],
                'release no longer matches data')
        self.raw,rinfo = _checked_index(self._folders[RAW],prefix,marker,contract,INDEX)
        self.parents,pinfo = _checked_index(self._folders[PARENT],prefix,marker,contract,INDEX)
        crops,cinfo = _checked_index(self._folders[CROPS],prefix,marker,contract,CROP_INDEX)
        self.crops = crops[cinfo['seeds'].index(self.seed)]
        self.order = np.load(plan/str(self.seed)/'order.npy',mmap_mode='r',allow_pickle=False)
        self.pairs = None
        if split=='train':
            self.pairs = np.load(plan/str(self.seed)/'pairs.npy',mmap_mode='r',allow_pickle=False)
            self.pairs = self.pairs[:,2:].reshape(30_000,3,5)
            self.stress_indices = np.load(plan/'stress.npy',allow_pickle=False)
            self.stress_parents = np.asarray(pinfo['stress'],dtype='<i8')
        self.count = rinfo['count']

    def __getstate__(self):
        return self._args

    def __setstate__(self,args):
        self.__init__(*args)

    def __len__(self):
        return len(self.order)

    def _map(self,kind,shard,suffix):
        if self._pid!=os.getpid():
            self._handles.clear()
            self._pid = os.getpid()
        key = (kind,shard,suffix)
        if key not in self._handles:
            path = self._folders[kind]/'arrays'/f'{shard:07d}.{suffix}'
            self._handles[key] = np.memmap(path,mode='r',dtype='u1')
            if len(self._handles)>128:
                self._handles.popitem(last=False)
        self._handles.move_to_end(key)
        return self._handles[key]

    def __getitem__(self,index):
        ordinal = None
        if isinstance(index,tuple):
            ordinal,index = index
        i = int(index)
        if not 0<=i<len(self.raw):
            raise IndexError(index)
        r = self.raw[i]
        if r['shard']<0:
            raise KeyError(f'uncached legacy row {i}')
        require(r['old_index']==i and r['uid']==self.table[i]['id'],'source UID changed')
        t,n = int(r['T']),int(r['N'])
        shard = int(r['shard'])
        result = _side(self._map(RAW,shard,'u8'),int(r['y_offset']),t,n)
        x = np.ndarray((t,n),dtype='<f8',buffer=self._map(RAW,shard,'f64'),offset=int(r['x_offset']))
        result['values'] = torch.from_numpy(x.copy())
        result['index'] = i
        if ordinal is not None:
            result['ordinal'] = int(ordinal)
        return result

    def short(self,step):
        step = int(step)
        if not 1<=step<=len(self.crops):
            raise IndexError(step)
        row = self.crops[step-1]
        if row['step']!=step or row['seed']!=self.seed:
            raise KeyError(f'uncached short step {step}')
        i = int(row['old_index'])
        require(self.table[i]['id']==row['uid'],'crop UID')
        original = self[i]
        s,e,b = (int(row[k]) for k in ('begin','end','ref_begin'))
        require(0<=b<=s<e<=len(original['time']) and s==row['ref_end'] and b==max(0,s-512),
                'invalid crop extent')
        result = {k:original[k][s:e] for k in ('values','observed','time','Y','Y_known')}
        n = original['values'].shape[1]
        result['time'] = result['time']-result['time'][0]
        valid = result['observed'].any(0) & original['channel_valid']
        result.update(index=i,channel_valid=valid,E=original['E'] & valid,
                      R=torch.from_numpy(row['R_crop'][:n].copy()),
                      R_known=torch.from_numpy(row['K_crop'][:n].copy()),
                      reference=original['values'][b:s],reference_observed=original['observed'][b:s])
        return result

    def parent_lazy(self,parent_id):
        """Private copy-on-write full grids. Slicing loads only touched pages.

        Give each request fresh mappings. Accidentally writing into a previous
        returned tensor cannot affect this record or the on-disk cache.
        """
        i = int(parent_id)
        if not 0<=i<len(self.parents):
            raise IndexError(i)
        r = self.parents[i]
        if r['shard']<0:
            raise KeyError(f'uncached parent {i}')
        T,n,shard = int(r['T']),int(r['N']),int(r['shard'])
        base = self._folders[PARENT]/'arrays'
        x = np.memmap(base/f'{shard:07d}.f64',mode='c',dtype='<f8',shape=(T,n),
                      offset=int(r['x_offset']))
        y = np.memmap(base/f'{shard:07d}.u8',mode='c',dtype='?',shape=(2,T),
                      offset=int(r['y_offset']))
        valid = torch.ones(n,dtype=torch.bool)
        return dict(values=torch.from_numpy(x),observed=valid[None].expand(T,n),
                    time=torch.arange(T,dtype=torch.float64),channel_valid=valid,
                    Y=torch.from_numpy(y[0]),Y_known=torch.from_numpy(y[1]),index=i)

    def parent(self,parent_id,start=0,stop=None,*,target=None):
        """Only project labels of [target[0],target[1]) when a target is supplied."""
        i = int(parent_id)
        if not 0<=i<len(self.parents):
            raise IndexError(i)
        r = self.parents[i]
        if r['shard']<0:
            raise KeyError(f'uncached parent {i}')
        T,n,shard = int(r['T']),int(r['N']),int(r['shard'])
        a,b = int(start),T if stop is None else int(stop)
        u,v = (a,b) if target is None else map(int,target)
        require(0<=a<=u<v<=b<=T,'parent crop')
        x = np.ndarray((T,n),dtype='<f8',buffer=self._map(PARENT,shard,'f64'),offset=int(r['x_offset']))
        y = np.ndarray((2,T),dtype='?',buffer=self._map(PARENT,shard,'u8'),offset=int(r['y_offset']))
        return dict(values=torch.from_numpy(x[a:b].copy()),observed=torch.ones((b-a,n),dtype=torch.bool),
                    time=torch.arange(a,b,dtype=torch.float64),channel_valid=torch.ones(n,dtype=torch.bool),
                    Y=torch.from_numpy(y[0,u:v].copy()),Y_known=torch.from_numpy(y[1,u:v].copy()),index=i)