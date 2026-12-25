"""Shape-based six-rank scheduling. No step index, labels, or mutable device state.

Costs are milliseconds, deliberately rounded from warm, non-final CUDA events
in the H100 dual-view probe. The last event includes DDP waiting and is not a
service-time observation. Pair/crop estimates use lower envelopes and shape.
The estimates affect placement only. Masks and denominators stay UID-based.
"""
from functools import lru_cache
from math import inf
from .joint_pack import _groups


def _direct(b):
    return (262144 if b>=44 else 131072 if b>=20 else 65536 if b>=12
            else 32768 if b>=6 else 8192 if b>=2 else 4096 if b>=1 else 0)


@lru_cache(maxsize=8192)
def _time(kind,t,n,b,batch=1):
    """Model fixed launch overhead and rematerialization separately from geometry."""
    if t*n>(1048576 if b>=6 else 131072 if b>=2 else 32768) and kind!="short":
        return inf
    cells = batch*((t+7)//8)*8*n
    direct = cells<=_direct(b)
    u = cells/131072
    # Extra attention work grows with temporal length and channel count.
    area = u*(.77+.16*t/2048+.07*n/64)
    if kind=="joint":
        if n==1:
            return 180+28*batch+min(t,8192)*.015+(0 if direct else 100)
        return (325+800*area if direct else 450+1010*area)
    if kind=="clean":
        return (275+630*area if direct else 350+870*area)
    if kind=="masked":
        return (110+410*area if direct else 145+515*area)
    return (135 if n==1 else 260)+(510 if direct else 810)*area


def _pair(t,n,d,b):
    fine,coarse = min(t,2048),min((t+d-1)//d,2048)
    if b<=1 and fine*n>32768:
        return inf
    if n==1:
        return 180.
    cells = n*(fine+coarse)
    return (330 if fine==coarse else 480)+(380 if cells<=_direct(b) else 500)*cells/131072


def _affinities(shapes):
    """Use the packer's exact B<=4 geometry on bounded aspect-ratio pools."""
    pools = {}
    for i,(t,n) in enumerate(shapes):
        if t<=2048 and 2*((t+7)//8)*8*n<=65536:
            pools.setdefault(min(n,3),[]).append(i)
    matched = {}
    for pool in pools.values():
        pool.sort(key=lambda i:(shapes[i][0]/shapes[i][1],shapes[i]))
        # Avoid a group of 10 followed by a lone tail; keep DP cost bounded.
        size = (len(pool)+7)//8
        width = (len(pool)+size-1)//size
        for start in range(0,len(pool),width):
            slots = pool[start:start+width]
            for group in _groups([shapes[i] for i in slots],65536):
                if len(group)<2:
                    continue
                ids = tuple(slots[k] for k in group)
                for i in ids:
                    matched[i] = ids if i==ids[0] else None
    return matched


def _units(shapes,budgets):
    # On a zero-extra-budget rank pack_fast keeps individual calls.
    if any(not (0<t<=8192 and 0<n<=128) for t,n in shapes):
        raise ValueError("Primary window outside measured shape range")
    matches = _affinities(shapes)
    units = []
    for i,(t,n) in enumerate(shapes):
        if i in matches:
            if matches[i] is None:
                continue
            ids = matches[i]
            h,w = map(max,zip(*(shapes[j] for j in ids)))
            costs = tuple(_time("joint",h,w,b,len(ids)) if b>=1
                          else sum(_time("joint",*shapes[j],b) for j in ids)
                          for b in budgets)
            units.append(("joint",ids,costs))
        else:
            for k in (("clean","masked") if t*n>=131072 else ("joint",)):
                units.append((k,(i,),tuple(_time(k,t,n,b) for b in budgets)))
    return units


def _place(groups,load,unit,fill=False):
    costs = unit[2]
    ranks = range(6)
    if fill:
        ranks = [r for r in ranks if not groups[r] and costs[r]<inf] or ranks
    r = min(ranks,key=lambda r:load[r]+costs[r])
    if costs[r]==inf:
        raise RuntimeError("No eligible rank for task")
    groups[r].append(unit)
    load[r] += costs[r]


def _plan(main,extras,lookahead,fill=False):
    groups = [[] for _ in range(6)]
    load = [0.]*6
    # Plan both ordinary LPT and a lookahead schedule that reserves capacity
    # for expensive pairs. Re-dispatch the actual pairs after the main windows.
    for unit in sorted(main+(extras if lookahead else []),key=lambda x:-min(x[2])):
        _place(groups,load,unit,fill)
    if lookahead:
        groups = [[u for u in lane if u[0] not in ("pair","short")] for lane in groups]
        load = [sum(u[2][r] for u in lane) for r,lane in enumerate(groups)]
    for unit in extras:
        _place(groups,load,unit,fill)
    return (max(load),sum(load)) if all(groups) else (inf,inf),groups


def balanced(shapes,pairs,short_shape,budgets):
    """Return the original 24 main views, three indivisible pairs, and one crop."""
    from .joint_step import Job
    if len(shapes)!=24 or len(pairs)!=3 or len(budgets)!=6:
        raise ValueError("Only the six-card, global-24 recipe is supported")
    if sum(b>=6 for b in budgets)<3 or sum(b<=1 for b in budgets)>1:
        raise RuntimeError("Need at least three wide ranks and at most one narrow rank")
    main = _units(shapes,budgets)
    extra = [("pair",(i,),tuple(_pair(t,n,d,b) for b in budgets))
             for i,(_,t,n,_,d) in enumerate(pairs)]
    extra.sort(key=lambda x:-min(x[2]))
    extra.append(("short",(0,),tuple(_time("short",*short_shape,b) for b in budgets)))
    score,groups = min((_plan(main,extra,look) for look in (False,True)),key=lambda v:v[0])
    if score[0]==inf:
        # At least six main units, each eligible on >=3 ranks. Filling idle
        # lanes first leaves at most three empty. Each pair can fill any
        # non-narrow lane and the crop can always fill the sole narrow lane.
        score,groups = _plan(main,extra,False,fill=True)
        if score[0]==inf:
            raise RuntimeError("Every rank must receive a real task before DDP synchronization")
    return [[Job(k,i,costs[r]/len(ids)) for k,ids,costs in lane for i in ids]
            for r,lane in enumerate(groups)]
