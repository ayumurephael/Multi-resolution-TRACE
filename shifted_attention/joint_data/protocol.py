"""Frozen RNG streams and physical trajectory generation (D.3, D.4 and E.2)."""
from dataclasses import asdict
import itertools
import math

import numpy as np

WIDTHS = (1, 4, 8, 16, 32, 64, 128)
LENGTHS = (2048, 8192, 16384, 32768, 65536)
FAMILIES = ("linear", "additive", "interaction", "saturating")
DS = (1, 2, 4, 8, 16, 32)
REV = "3b31e5a33301e04f8606b601302814d08711d55e"


def d_bounds(T):
    return ((1, 1), (2, 32), (33, 208), (209, 512),
            (513, min(T-1, 2048)), (T//8, T//4),
            (T//4+1, T//2), (T//2+1, 7*T//8))


def make_plan(split, rng_for):
    m = 6 if split == "train" else 1
    def rng(*keys):
        return rng_for("parent-tsad-v1", 17, split, *keys)
    records = []
    for j, (T, family) in enumerate(itertools.product(LENGTHS, FAMILIES)):
        if m == 6:
            totals = np.full(6, 56)
            four = np.array([3, 15, 15, 15, 0, 0])
        else:
            totals = np.full(6, 9)
            totals[[2*j % 6, (2*j+1) % 6]] += 1
            four = np.array([0, 3, 3, 2, 0, 0])
        k = np.arange(1, 7)
        rest = totals-four-np.array([8*m,0,0,0,0,0])
        group = rng("rest", j).permutation(np.repeat(k, rest)).reshape(5,8*m)
        ks = [np.ones(8*m, dtype=int), np.repeat(k, four), *group]
        for n, raw in zip(WIDTHS, ks):
            count = rng("K", j, n).permutation(raw)
            bins = rng("duration",j,n).permutation(np.tile(np.arange(8), m))
            choices = [(0,-1)] * (2*m) + list(zip(count,bins))
            for slot, pos in enumerate(rng("slot",j,n).permutation(10*m)):
                K, category = choices[pos]
                records.append(dict(T=T,N=n,family=family,slot=slot,K=int(K),bin=int(category),mode="healthy"))
    faults = [i for i,r in enumerate(records) if r["K"]]
    M = len(faults)
    mixed = set(rng("mixed").permutation([i for i in faults if records[i]["K"]>1])[:M//10])
    proc = set(rng("process").permutation([i for i in faults if i not in mixed])[:M//2])
    for i in faults:
        records[i]["mode"] = "mixed" if i in mixed else "process" if i in proc else "observation"
    return records


def draw_events(ep, T, category, scale):
    from sster_data import catalog, sustained, planning
    if ep.k == 0:
        return []
    lo,hi = d_bounds(T)[category]
    lengths=np.arange(lo,hi+1,dtype=np.int64)
    pd=1./lengths
    r=ep.rng("parent/groups")
    sites=r.choice(ep.n,ep.k,replace=False)
    k_process={"process":ep.k,"observation":0}.get(ep.mode)
    if k_process is None:
        assert ep.mode=="mixed" and ep.k>1
        k_process=int(r.integers(1,ep.k))
    layers=["process"]*k_process+["observation"]*(ep.k-k_process)
    r.shuffle(layers)
    duration=r.choice(lengths,ep.k,p=pd/pd.sum())
    if ep.k>1 and r.integers(2)==0:
        starts=np.full(ep.k,r.integers(T-duration.max()+1))
    else:
        starts=np.array([r.integers(T-d+1) for d in duration])
    events=[]
    for group,(j,layer,u,d) in enumerate(zip(sites,layers,starts,duration)):
        if d==1:
            kind="L07"
        elif d==2:
            kind="P01"
        elif d<=512:
            kind=str(r.choice([k for k in planning.LOCAL if k!="L07" and catalog.MIN_LENGTH[k]<=d]))
        else:
            kinds=["P01","P02","P04"]
            if layer=="process":
                kinds.insert(2,"P03")
            kind=str(r.choice(kinds))
        events.append(sustained._event(r,group,0,layer,j,kind,64+u,64+u+d,scale))
    return events


def realize_parent(r, split, scale):
    from sster_data import catalog, episodes, replacement_plan as rp, scm, sustained
    T,N=r["T"],r["N"]
    assert np.isfinite(scale) and scale>0
    a=int(r["ancestor"])
    ep=rp.ReplacementEpisode(split,N,r["family"],a,0,r["K"],r["mode"],None,
                              healthy_kind="native",w=T)
    events=draw_events(ep,T,r["bin"],scale)
    order=ep.rng("parent/order").permutation(N)
    world=scm.world(split,N,ep.family,a)
    W,L=world.warm,world.lag
    A=64+T+128+3*L
    failures=[]
    rho=float(world.budget.sum(1).max())
    for retry in range(50):
        extra=0
        old=None
        try:
            frozen=catalog.normal_seasons(ep.rng("background"),N,W,A) if retry else None
            while True:
                base=catalog.normal_background(ep.rng("background",retry),N,W,A,extra=extra,
                                               frozen_seasons=frozen)
                bg=sustained.background(ep,base,64,scale,retry)
                if old is not None and not np.array_equal(bg.b[:len(old)],old):
                    raise ArithmeticError("tail regeneration changed the prefix")
                J=np.zeros_like(bg.b)
                q=np.zeros_like(bg.b)
                direct=np.zeros((A+extra,N),bool)
                for e in events:
                    rr=ep.rng(e.params["stream"])
                    op=(sustained.persistent_signal(bg,e,rr,scale) if e.kind.startswith("P")
                        else catalog.local_wave(e.kind,e.stop-e.start,rr,e.amplitude))
                    (J if e.layer=="process" else q)[W+e.start:W+e.stop,e.target]+=op
                    direct[e.start:e.stop,e.target]=True
                X0,XJ,U=scm.solve(np.ascontiguousarray(bg.b),J,True,*world.args)
                X0,XJ,U=X0[W:],XJ[W:],U[W:]
                X=XJ+q[W:]
                delta=np.abs(XJ-X0)
                if not all(np.isfinite(x).all() for x in (X0,XJ,U,X,delta)):
                    raise episodes.NumericalFailure("nonfinite")
                if max(np.max(np.abs(x[:A])) for x in (X0,XJ,X))>256:
                    raise episodes.NumericalFailure("out of range")
                if X0[:A].std(0).max()<.001:
                    raise episodes.NumericalFailure("flat")
                if np.any(delta-U>1e-10*(1+U)):
                    raise ArithmeticError("budget")
                B=float(delta[-3-L:-3].max())
                assert all(e.stop<=64+T for e in events)
                if B<=.25*scale or extra==65536:
                    break
                old=bg.b
                inc=L if rho==0 else L*math.ceil(math.log(B/(.25*scale))/-math.log(rho))
                extra=min(65536,extra+inc+3)
            break
        except (episodes.NumericalFailure,np.linalg.LinAlgError) as err:
            failures.append(str(err))
    else:
        raise RuntimeError((ep.id,failures))
    H,active=episodes.hysteresis(delta.max(axis=1)/scale)
    Y=H|direct.any(1)
    q1,med,q3=np.quantile(X[:64],[.25,.5,.75],axis=0,method="linear")
    div=np.where(q3-q1>=.001,np.maximum(.001,(q3-q1)/1.349),1.)
    def witness_space(x):
        return np.clip((x-med)/div,-30,30).astype("f4").astype("f8")
    visible=np.abs(witness_space(X)-witness_space(X0))>1e-5
    known=~Y|(visible&(direct|(delta>=.25*scale))).any(axis=1)
    if ep.mode in ("observation","healthy"):
        assert not np.any(delta) and np.array_equal(Y,direct.any(1))
    if ep.mode=="healthy":
        assert not np.any(Y) and np.all(known)
    region=slice(64,64+T)
    row=np.ascontiguousarray(X[region][:,order],dtype="<f8")
    y=np.ascontiguousarray(np.stack((Y[region],known[region])),dtype="u1")
    private=dict(ancestor=a,physical_to_exported=np.argsort(order).tolist(),
                 events=[asdict(e) for e in events],scale=scale,retry=retry,
                 failures=failures,guard=extra,censored=bool(B>.25*scale or active))
    return ep.id,row,y,private


def sample(seed,step,items):
    assert len(items)==24 and step>=1
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([5968,seed,step])))
    j=int(rng.integers(24))
    idx,D=items[j]
    L=len(idx);length=min(L,int(rng.choice([1,2,4,8,16,64,256,512])))
    ids=np.flatnonzero(D[idx].any(1))
    if len(ids):
        anchor=int(rng.choice(ids));lo=max(0,anchor-length+1);hi=min(anchor,L-length)
    else:lo,hi=0,L-length
    start=int(rng.integers(lo,hi+1))
    return j,start,start+length
def targets(idx,D,Y,observed,visible,orig_r,orig_known,eligible,s,e):
    # idx absolute post-burn-in integer time indices. D and Y are dense.
    k=idx[s:e]
    assert len(k) and (np.diff(k)>0).all()
    sl=slice(int(k[0]),int(k[-1])+1)
    r=D[sl].any(0)
    witness=(D[k]&visible[s:e]&observed[s:e]).any(0)
    original=orig_known&eligible&observed[s:e].any(0)
    if witness.any(): known=(~r|witness)
    elif r.any() or Y[sl].any(): known=np.zeros_like(r)
    else: known=~orig_r
    return r,known&original&(~orig_r|r)

def produce(seed=17,steps=30000):
    # PCG64: independent streams for parent enumeration, tile and rate
    gp,gt,gd=[np.random.Generator(np.random.PCG64(np.random.SeedSequence([5967,seed,s]))) for s in range(3)]
    n=steps*3
    ids=np.concatenate([gp.permutation(8400) for _ in range((n+8399)//8400)])[:n]
    rng=gt.integers(0,128,size=n)
    d=np.array([2,4,8,16,32])[gd.integers(0,5,size=n)]
    lengths=np.array([2048,8192,16384,32768,65536])
    widths=np.array([1,4,8,16,32,64,128])
    T=lengths[ids//1680];N=widths[(ids//60)%7]
    k=rng%(T//512)
    return np.stack([np.arange(n)//3+1,np.arange(n)%3,ids,T,N,k,d],1).astype('<i8')
