"""Time- and card-aware dual-view dispatch with one physical window per call."""
from statistics import median


def calibrate(records):
    """Separate launch cost from contention on large shapes, ignoring JIT outliers.

    The raw measurements remain in the geometry artifact. A device that is fast
    for narrow inputs can still be a poor choice for wide, long trajectories.
    """
    times=[]
    for rec in records:
        times.append({(x["t"],x["n"]):1000.*x["joint"]["seconds"]
                      for x in rec["rows"] if x["joint"]["ok"]})
    keys=sorted(set().union(*times))
    typical={k:median(costs[k] for costs in times if k in costs) for k in keys}
    for row,timing in zip(records,times):
        cpu=median(v for (t,n),v in timing.items() if t<=1024 and 4<=n<=16)
        busy=[v/typical[t,n] for (t,n),v in timing.items() if t*n>=131072]
        ratio=median(busy) if busy else median(v/typical[k] for k,v in timing.items())
        # Use the closest heavier observation to bound cold compilation spikes.
        costs={}
        for t,n in keys:
            if (t,n) not in timing:
                continue
            x=timing[t,n]
            if t*n>=131072:
                center=typical[t,n]*ratio
                x=min(1.22*center,max(.78*center,x))
            else:
                neighbors=[timing[k] for k in ((t*2,n),(t,2*n)) if k in timing]
                if neighbors:
                    x=min(x,1.15*min(neighbors))
                if t*n<=16384 and n>1 and t<=2048:
                    x=min(1.25*cpu,max(.77*cpu,x))
            costs[f"{t}:{n}"]=x
        row["card"]["train_cost"]=costs


def place(shapes,cards):
    """Choose joint or split for the largest jobs, keeping every eligible lane busy.

    Only use measured rectangles. Do not treat missing timing as zero.
    Arrival order within an update is free because masks and global counts
    are defined on the original 24 ordinals.
    """
    estimates=[]
    for t,n in shapes:
        hi=max(256,1<<(t-1).bit_length())
        fraction=0. if hi==256 else 2*(hi-t)/hi
        vals={}
        for r,c in enumerate(cards):
            if not any(t<=x and n<=y for x,y in c["limits"]["joint"]):
                continue
            cost=c["train_cost"]
            high=cost.get(f"{hi}:{n}")
            if high is None:continue
            low=cost.get(f"{hi//2}:{n}",high)
            vals[r]=high+fraction*(low-high)
        if not vals:return None
        estimates.append(vals)
    fastest=[min(x.values()) for x in estimates]
    index=sorted(range(24),key=lambda i:-fastest[i])
    # Only long or wide windows can repay the extra launch overhead.
    split={i for i in index[:6] if shapes[i][0]*shapes[i][1]>=131072}
    jobs=[]
    for i in index:
        for kind in (("clean","masked") if i in split else ("joint",)):
            def cost(m):
                if kind=="joint":return m
                return (.59 if kind=="clean" else .43)*m+55.
            allowed={r:cost(t) for r,t in estimates[i].items() if
                     any(shapes[i][0]<=x and shapes[i][1]<=y for x,y in cards[r]["limits"][kind])}
            if not allowed:return None
            jobs.append((i,kind,allowed))
    jobs.sort(key=lambda j:-min(j[2].values()))
    groups=[[] for _ in cards]
    loads=[0.]*len(cards)
    for pos,(i,kind,costs) in enumerate(jobs):
        empty=[r for r in range(6) if not groups[r]]
        options=[r for r in costs if r in empty] if len(jobs)-pos==len(empty) else costs
        if not options:return None
        r=min(options,key=lambda r:loads[r]+costs[r])
        groups[r].append((i,kind))
        loads[r]+=costs[r]
    if not all(groups):return None
    return groups
