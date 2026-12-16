"""Deterministic split-top-six scheduling subject to rank-specific measured shape limits."""
from functools import lru_cache
import hashlib
import json
import numpy as np
from .profiling import forward_flops
from .rank_balance import rank_offsets

POLICY_VERSION = "scope6-top6-guarded-v1"
KINDS = ("joint","clean","masked")


def policy_digest(cards):
    if len(cards)!=6 or len({r["device_uuid"] for r in cards})!=6:
        raise ValueError("need six distinct qualified devices in logical rank order")
    for card in cards:
        if card["minimum_free_mib"]<=0 or not card["evidence"]:
            raise ValueError("need independently established memory floor and qualification evidence")
        if set(card["limits"])!=set(KINDS):
            raise ValueError("each card needs separate measured joint, clean and masked shape envelopes")
        for bounds in [*card["limits"].values(),card.get("fallback_joint_limits",[])]:
            if any(t<=0 or n<=0 for t,n in bounds):raise ValueError("invalid shape envelope")
    text=json.dumps([POLICY_VERSION,cards],sort_keys=True,separators=(",",":"))
    return hashlib.sha256(text.encode()).hexdigest()


def admit_devices(cards,current):
    """current must be a fresh {GPU UUID: free MiB} snapshot before starting/resuming."""
    policy_digest(cards)
    for card in cards:
        if current.get(card["device_uuid"],-1)<card["minimum_free_mib"]:
            raise RuntimeError("GPU memory admission failed for "+card["device_uuid"])


@lru_cache(maxsize=8192)
def view_work(cfg,t,n):
    p=(t+cfg.patch_width-1)//cfg.patch_width
    f=forward_flops(cfg,1,t,n,round(n*(.15*p-.15**p)))
    extra=f.get("slot_replay_work",0)
    return dict(joint=f["joint"]+extra,clean=f["total"]+extra,
                masked=f["auxiliary"]+f.get("native_tokenizer",f["tokenizer"]))


def _permutation(compatible):
    """Keep identical queues when possible, then find a full rank-to-queue matching."""
    def solve(r,chosen):
        if r==6:return chosen
        for j in (r,*(i for i in range(6) if i!=r)):
            if j in chosen or not compatible[r,j]:continue
            ans=solve(r+1,chosen+[j])
            if ans is not None:return ans
        return None
    return solve(0,[])


def _suffix_possible(allowed,capacities):
    """Bipartite matching between remaining view tasks and physical rank slots."""
    slots=np.repeat(np.arange(6),capacities)
    if len(allowed)!=len(slots):return False
    occupancy=[-1]*len(slots)
    def put(job,visited):
        for j,r in enumerate(slots):
            if visited[j] or not allowed[job,r]:continue
            visited[j]=True
            if occupancy[j]==-1 or put(occupancy[j],visited):
                occupancy[j]=job
                return True
        return False
    return all(put(k,[False]*len(slots)) for k in np.argsort(np.sum(allowed,axis=1),kind="stable"))



def _weighted_placement(tasks, shapes, sizes, cards):
    """Adapt the number of local microtasks, never the 24-window update.

    Restrict each task by its measured envelope. Use a six-vertex matching
    to reserve one compatible job per participating rank, preferring cheap
    assignments on slower cards. Dispatch the remaining work by predicted
    finish time. Placing the largest jobs first also leaves the shortest
    task at each queue's synchronization point.
    """
    speeds = [c["train_speed"] for c in cards]
    if any(not 0 < s <= 2 for s in speeds):
        raise ValueError("invalid relative training speed")
    def ok(r,job):
        i,kind=job
        t,n=shapes[i]
        return any(t<=x and n<=y for x,y in cards[r]["limits"][kind])
    def cost(job):
        i,kind=job
        t,n=shapes[i]
        # Shape timing captures the large per-call launch floor missing in
        # pure FLOP estimates. Masked/clean shares still use the work ledger.
        key=f"{max(256, 1 << (t-1).bit_length())}:{n}"
        estimate=cards[0]["joint_ms"].get(key)
        if estimate is None:
            raise RuntimeError(f"unmeasured geometry {key}")
        if kind=="joint":
            return estimate
        return estimate * sizes[i][kind]/(sizes[i]["clean"]+sizes[i]["masked"])
    jobs=sorted(tasks,key=cost,reverse=True)
    eligible=[[r for r in range(6) if ok(r,job)] for job in jobs]
    if any(not valid for valid in eligible):
        return None
    reserved={}
    compatible=[[i for i in range(len(jobs)) if r in eligible[i]] for r in range(6)]
    def match(r,visited):
        # Prefer free tasks before attempting to displace previous matches.
        choices=compatible[r]
        if speeds[r] < .8:
            choices=choices[::-1]
        for pos in sorted(choices,key=reserved.__contains__):
            if pos in visited:
                continue
            visited.add(pos)
            if pos not in reserved or match(reserved[pos],visited):
                reserved[pos]=r
                return True
        return False
    if not all(match(r,set()) for r in sorted(range(6),key=lambda x:(len(compatible[x]),-speeds[x]))):
        return None
    groups=[[] for _ in range(6)]
    loads=[0.]*6
    for pos,r in reserved.items():
        loads[r]+=cost(jobs[pos])/speeds[r]
    for pos,job in enumerate(jobs):
        r=reserved.get(pos)
        if r is None:
            effort=cost(job)
            r=min(eligible[pos], key=lambda j:loads[j]+effort/speeds[j])
            loads[r]+=effort/speeds[r]
        groups[r].append(job)
    return groups


def make_plan(table,indices,cfg,cards):
    """Returns kind and six rows of (canonical slot, view); no input is dropped."""
    if len(indices)!=24 or len(cards)!=6:raise ValueError("expected 24 windows and 6 ranks")
    rows=[table[idx] for idx in indices]
    shapes=[(int(r["t"]),int(r["n"])) for r in rows]
    sizes=[view_work(cfg,*s) for s in shapes]
    order=sorted(range(24),key=lambda i:-sizes[i]["joint"])
    tasks=[(i,k) for i in order[:6] for k in ("clean","masked")]+[(i,"joint") for i in order[6:]]
    tasks.sort(key=lambda j:-sizes[j[0]][j[1]])
    if "train_cost" in cards[0]:
        from .gw_placement import place
        assignment=place(shapes,cards)
        if assignment is not None:
            return "weighted",assignment
        # Rare shape sets may require the general matching fallback.
    if "train_speed" in cards[0]:
        plan=_weighted_placement(tasks,shapes,sizes,cards)
        if plan is None:
            plan=_weighted_placement([(i,"joint") for i in order],shapes,sizes,cards)
        if plan is None:
            raise RuntimeError("no measured assignment covering all six devices")
        return "weighted",plan
    def permitted(r,task,fallback=False):
        i,k=task;t,n=shapes[i]
        bounds=cards[r]["limits"][k]
        if fallback:bounds=cards[r].get("fallback_joint_limits",bounds)
        return any(t<=x and n<=y for x,y in bounds)
    def effort(group):return sum(sizes[i][k] for i,k in group)
    def aligned(groups,fallback=False):
        valid=np.array([[all(permitted(r,j,fallback) for j in q) for q in groups] for r in range(6)])
        if valid.diagonal().all():return list(range(6))
        return _permutation(valid)
    groups=[[] for _ in range(6)];loads=np.zeros(6)
    for job in tasks:
        r=int(loads.argmin());groups[r].append(job)
        loads[r]=np.inf if len(groups[r])==5 else loads[r]+sizes[job[0]][job[1]]
    perm=aligned(groups)
    if perm is not None:
        return ("mixed" if perm==list(range(6)) else "mixed-swap"),[groups[i] for i in perm]
    native=[[(int(i),"joint") for i in row] for row in rank_offsets(table,indices,6,4,config=cfg)]
    def packed(jobs,per_rank,fallback=False):
        ok=np.asarray([[permitted(r,j,fallback) for r in range(6)] for j in jobs])
        remaining=np.full(6,per_rank,dtype=int);loads=np.zeros(6);groups=[[] for _ in range(6)]
        if not _suffix_possible(ok,remaining):return None
        for k,job in enumerate(jobs):
            for r in np.argsort(loads,kind="stable"):
                if not ok[k,r] or not remaining[r]:continue
                remaining[r]-=1
                if _suffix_possible(ok[k+1:],remaining):
                    groups[r].append(job);loads[r]+=sizes[job[0]][job[1]]
                    break
                remaining[r]+=1
            else:raise AssertionError("feasibility invariant failed")
        return groups
    native_order=aligned(native,fallback=True)
    if native_order is None:
        fitted=packed([(i,"joint") for i in order],4,fallback=True)
    else:
        fitted=[native[j] for j in native_order]
    fitted_mixed=packed(tasks,5)
    if fitted_mixed is not None and (fitted is None or max(map(effort,fitted_mixed))<=max(map(effort,fitted))):
        return "mixed-packed",fitted_mixed
    if fitted is None:raise RuntimeError("no qualified complete six-rank schedule")
    return "joint",fitted
