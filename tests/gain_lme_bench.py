"""Direct CUDA parity and synchronized timing against the unchanged production LME.

From the checkout root:
    python -u tests/gain_lme_bench.py
    python -u tests/gain_lme_bench.py --quick
    python -u tests/gain_lme_bench.py --tile 64 --cases 128x1024 128x512 64x128
No model parameters or production source files are modified.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn import functional as F
sys.path.insert(0, str(Path.cwd()))
from shifted_attention.gw_srsa import _UnitLME
from shifted_attention._gw_lme_triton import UnitLMECuda


def emit(**kw):
    print(json.dumps(kw),flush=True)


def inputs(i, j, p, tile, b=1, cropped=False, empty=False):
    h, k, d = 8, 2, 32
    extra = 3 if cropped else 0
    def side(n):
        x = torch.randn((b,h,k,p,n+extra,d),device='cuda')
        mask = torch.rand(x.shape[:-1],device='cuda')>0.15
        mask[...,0] = False
        if empty:
            mask.zero_()
        # A masked query must not consume any keys, including its own channel.
        # Keep its data nonzero so omitted masks cannot pass by accident.
        return F.normalize(x, dim=-1)[...,:n,:].requires_grad_(),mask[...,:n]
    q,qo = side(i)
    r,ro = side(j)
    ids = (torch.arange(i,device='cuda')[:,None] != torch.arange(j+extra,device='cuda')[None,:])[:,:j]
    a = torch.linspace(.1, 5., h*k, device='cuda').view(h,k).requires_grad_()
    ds = torch.randn((b,h,k,j,i),device='cuda').transpose(-1,-2) / (b*i*j)**.5
    return (q,r,qo,ro,ids,a,tile),ds


def execute(fn, args, ds):
    s,n = fn.apply(*args)
    if ds is None:
        return s,n
    grads = torch.autograd.grad(s,(args[0],args[1],args[5]),ds)
    return s,n,*grads


def check(x, ds):
    ref = execute(_UnitLME,x,ds)
    got = execute(UnitLMECuda,x,ds)
    torch.testing.assert_close(got[1],ref[1],rtol=0,atol=0)
    errors = {}
    for idx,key in ((0,'s'),(2,'dq'),(3,'dk'),(4,'da')):
        errors[key] = (got[idx]-ref[idx]).abs().max().item()
        torch.testing.assert_close(got[idx],ref[idx],rtol=2e-4,atol=2e-5 if idx!=4 else 1e-4)
    assert not got[1].requires_grad
    assert (got[0][got[1]==0] == 0).all()
    emit(parity='pass',shape=list(x[0].shape),sources=x[1].size(-2),tile=x[-1],max_abs=errors)


def timed(fn, x, ds, reps, rounds):
    for _ in range(2):
        execute(fn,x,ds)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    times = []
    for _ in range(rounds):
        start = time.perf_counter()
        for _ in range(reps):
            execute(fn,x,ds)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start)/reps)
    peak = torch.cuda.max_memory_allocated()-base
    return dict(median_ms=statistics.median(times),peak_extra_MiB=peak/2**20,ms=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tile',type=int,default=128)
    parser.add_argument('--cases',nargs='+',default=['16x16','32x128','64x128','128x128','128x256','128x1024'])
    parser.add_argument('--reps',type=int,default=8)
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--test-only',action='store_true')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(17)
    emit(device=torch.cuda.get_device_name(),torch=torch.__version__,tf32=torch.backends.cuda.matmul.allow_tf32)
    tile = args.tile
    check(*inputs(7,9,13,tile,b=2,cropped=True))
    check(*inputs(6,3,tile+1,tile,b=2,cropped=True))
    check(*inputs(4,4,1,tile,empty=True))
    check(*inputs(8,8,2*tile+7,tile,empty=True))
    if args.quick:
        args.cases=['128x128','128x256']
        args.rounds,args.reps=2,4
    for case in args.cases:
        n,p = map(int,case.split('x'))
        x,ds = inputs(n,n,p,tile)
        check(x,ds)
        if not args.test_only:
            for name,upstream in (('fwd',None),('fwd_vjp',ds)):
                old = timed(_UnitLME,x,upstream,args.reps,args.rounds)
                new = timed(UnitLMECuda,x,upstream,args.reps,args.rounds)
                emit(case=case,mode=name,production=old,candidate=new,
                     speedup=old['median_ms']/new['median_ms'])
    emit(status='all checks passed')


if __name__=='__main__':
    main()
