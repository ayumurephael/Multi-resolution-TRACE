"""Multiplex exact legacy GP solves across CPU replay workers, Linux only.

One slot per worker. Never merge jobs into a different Cholesky batch or change the
floating-point backend. Each CPU worker verifies every regenerated public tensor.
"""
from contextlib import contextmanager
import ctypes
import multiprocessing as mp
import os
import traceback
import numpy as np

_SLOT = 128 * 256 * 257


def _arrays(buf, worker_id, count, knots):
    if not (1<=count<=128 and 1<=knots<=256):
        raise ValueError('unsupported GP geometry')
    raw = np.frombuffer(buf,dtype=np.float64,count=_SLOT,offset=_SLOT*8*worker_id)
    size = count*knots*knots
    return raw[:size].reshape(count,knots,knots),raw[size:size+count*knots].reshape(count,knots,1)


def _serve(device, buf, requests, responses):
    import torch
    from sster_data.catalog import factor
    torch.cuda.set_device(device)
    with torch.no_grad():
        while True:
            work = requests.get()
            if work is None:
                return
            i,count,n = work
            try:
                matrices,normal = _arrays(buf,i,count,n)
                cov = torch.as_tensor(matrices,device=device)
                eye = torch.eye(n,device=device,dtype=cov.dtype)
                ch,info = torch.linalg.cholesky_ex(cov+1e-8*eye)
                bad = info.ne(0)
                if bad.any():
                    ch[bad] = torch.as_tensor(np.stack([factor(x) for x in matrices[bad.cpu().numpy()]]),
                                              device=device)
                normal[:] = (ch@torch.as_tensor(normal,device=device)).cpu().numpy()
                del cov,eye,ch,info,bad
                responses[i].send(None)
            except Exception:
                responses[i].send(traceback.format_exc())


def _bind(state):
    from sster_data import catalog
    buf,requests,readers,slots = state
    with slots.get_lock():
        i = slots.value
        slots.value += 1
    if i>=len(readers):
        raise RuntimeError('a replay worker died, stop and restart from sealed shards')

    def fields(rng,count,warm,duration,t):
        grid = catalog._gp_grid(warm,duration)
        knots = grid.knots
        matrices,normal = _arrays(buf,i,count,len(knots))
        for j,component_rng in enumerate(catalog.streams(rng,count)):
            matrices[j] = grid.covariance(component_rng)
        normal[:] = rng.standard_normal((count,len(knots),1))
        requests.put((i,count,len(knots)))
        if not readers[i].poll(300):
            raise TimeoutError(f'GP worker {i} stalled')
        error = readers[i].recv()
        if error:
            raise RuntimeError(error)
        return np.stack([np.interp(t,knots,y) for y in normal[:,:,0]],axis=1)
    catalog.gp_fields = fields


def init(state, initializer, args):
    # A CPU process must never instantiate a CUDA context.
    os.environ['SSTER_GP_DEVICE'] = 'broker'
    _bind(state)
    if initializer is not None:
        initializer(*args)


@contextmanager
def pool(clients, servers, initializer=None, args=()):
    ctx = mp.get_context('fork')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if not visible[0] or not 1<=servers<=clients:
        raise ValueError('set CUDA_VISIBLE_DEVICES and 1 <= servers <= clients')
    buf = ctx.RawArray(ctypes.c_double,clients*_SLOT)
    requests = ctx.SimpleQueue()
    receivers,senders = zip(*(ctx.Pipe(False) for _ in range(clients)))
    state = buf,requests,receivers,ctx.Value('i',0)
    procs = []
    try:
        for i in range(servers):
            p = ctx.Process(target=_serve,args=(f'cuda:{i%len(visible)}',buf,requests,senders),daemon=True)
            p.start()
            procs.append(p)
        with ctx.Pool(clients,initializer=init,initargs=(state,initializer,args)) as workers:
            yield workers
    finally:
        for p in procs:
            if p.is_alive():
                requests.put(None)
        for p in procs:
            p.join(10)
            if p.is_alive():
                p.terminate()
                p.join()