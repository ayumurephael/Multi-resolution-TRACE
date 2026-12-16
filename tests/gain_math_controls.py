"""Independent scalar controls and numerical stress checks. All randomly generated inputs."""
import json
import numpy as np
import torch
from scipy.optimize import minimize
from shifted_attention.gw_reference import GainSRSA, solve, project, trajectories, attend, affinities

torch.set_default_dtype(torch.float64)
torch.manual_seed(17)
torch.set_num_threads(1)
rng = np.random.default_rng(17)
eps = 1.e-6


def independent(u, g, c):
    w = u / (c*(g@u + eps))
    p = np.zeros_like(u)
    history = []
    for _ in range(3):
        trial = p - w*(c*(g@p)-u)
        lo, hi = 0., max(0., (trial/w).max())
        if trial.clip(min=0).sum() > 1:
            for _ in range(70):
                mu = (lo + hi) / 2
                if (trial - mu*w).clip(min=0).sum() > 1:
                    lo = mu
                else:
                    hi = mu
        p = (trial - lo*w).clip(min=0)
        history.append(p)
    return np.array(history)


def lazy(u,g,c,chunk=4):
    # A per-row exact alternative, no fixed shortlist. Rebuild the candidate set each round.
    a = torch.zeros_like(u)
    pi = torch.zeros_like(u)
    history = []
    count = 0
    for t in range(3):
        upper = a+u
        indices = upper.detach().argsort(descending=True)
        m = len(indices)
        active = torch.where(pi > 0)[0]
        for k in range(chunk, m+chunk, chunk):
            sel = indices[:k]
            beta = u[sel]/(g[sel]@u + eps)
            r = upper[sel] - c * (g[sel][:,active] @ pi[active])
            x,p,_,mu = project(r,beta,c)
            if k>=m or upper[indices[k]] < mu.item() - 1.e-10:
                a = torch.zeros_like(a).scatter(0,sel,x)
                pi = torch.zeros_like(pi).scatter(0,sel,p)
                history.append(pi)
                count += int(k<m)
                break
    return torch.stack(history),count


def study():
    errors, objective, gaps, violations, lazy_dev, grads, skips = [], [], [], [], [], [], 0
    upper_bounds=[]
    repairs=[]
    for step in range(160):
        n = [2,5,13,31][step%4]
        f = rng.normal(size=(n,7))
        if step%3==0:
            f[-1] = f[0]
        f /= np.linalg.norm(f,axis=1)[:,None]
        g = (f @ f.T)**2
        u = rng.uniform(.02,1.1,n)
        c = 10**rng.uniform(-1.3,.6)
        if step%5==0:
            u[-1]=1.e-9
        U,G,C = [torch.tensor(v,requires_grad=True) for v in (u,g,c)]
        p,nu,h = solve(U,G,C)
        hs = torch.stack(h)
        assert min(float(nu.detach()), float(hs.detach().min()))>=-1.e-12
        assert hs.detach().sum(1).max()<=1+1.e-11
        assert abs((p.sum()+nu).item()-1)<1.e-11
        control = independent(u,g,c)
        errors.append(abs(hs.detach().numpy()-control).max())
        check,skip = lazy(U,G,C)
        skips += skip
        lazy_dev.append((hs-check).abs().max().item())
        v=torch.randn_like(p)
        a=torch.autograd.grad((p*v).sum(),(U,G,C))
        b=torch.autograd.grad((check[-1]*v).sum(),(U,G,C))
        # Both operations are restricted to symmetric G.
        grads.extend([(a[j]-b[j]).abs().max().item() for j in (0,2)])
        delta=a[1]-b[1]
        grads.append(((delta+delta.T)*.5).abs().max().item())
        fun=lambda x: c*.5*x@g@x-u@x
        jac=lambda x: c*g@x-u
        z0=p.detach().numpy()
        z=z0.clip(min=0)
        z=z/max(1.,z.sum())
        repairs.append(abs(z0-z).max())
        violations.extend(np.diff([0.] + [fun(q) for q in control]))
        sol=minimize(fun,z,jac=jac,bounds=[(0.,1.)]*n,
            constraints=dict(type='ineq',fun=lambda x:1-x.sum(),jac=lambda x:-np.ones_like(x)),
            method='SLSQP',options=dict(ftol=1.e-13,maxiter=500))
        assert sol.success
        err = fun(z)-sol.fun
        fw = z@jac(z)-min(0.,jac(z).min())
        assert -1.e-9<=err<=fw+1.e-8
        ref=sol.x.clip(min=0)
        ref=ref/max(1.,ref.sum())
        lb=fun(ref) - ref@jac(ref) + min(0.,jac(ref).min())
        upper_bounds.append(min(fw,fun(z)-lb))
        objective.append(err)
        gaps.append(fw)
    assert max(errors+lazy_dev) < 1.e-10 and max(grads) < 1.e-8 and max(violations)<1.e-11
    return dict(rows=len(errors), bisection_max=max(errors), max_increase=max(0.,max(violations)),
        cert_max=max(lazy_dev),cert_grad_max=max(grads),cert_early_stops=skips,
        obj_gap_quantiles=np.quantile(objective,[.5,.95,1]).tolist(),
        max_feasibility_repair=max(repairs),certified_upper_quantiles=np.quantile(upper_bounds,[.5,.95,1]).tolist(),
        fw_quantiles=np.quantile(gaps,[.5,.95,1]).tolist())


def special():
    tensor=torch.tensor
    u=tensor([.8,.5,.216])
    G=tensor([[1.,.5,0],[.5,1.,0],[0.,0.,1.]])
    _,_,hist=solve(u,G,tensor(.6))
    assert hist[0][2]==0 and hist[1][2]>0
    dups=[]
    coupled=[]
    for n in [1,2,8,32]:
        g=torch.eye(n+1)
        g[:n,:n]=1
        v=torch.full((n+1,),.4)
        pi,_,_=solve(v,g,tensor(1.))
        diagonal=solve(v,torch.eye(n+1),tensor(1.))[0]
        dups.append([n,pi[:n].sum().item(),diagonal[:n].sum().item()])
        g[-1,:-1]=g[:-1,-1]=.5
        p=solve(v,g,tensor(1.))[0]
        coupled.append([n,p[:-1].sum().item(),p[-1].item()])
    keys=tensor([[[[[[1.,0.],[1.,0.]], [[-1.,0.],[-1.,0.]], [[1.,0.],[1.,0.]]]]]])
    seen=torch.ones(1,3,2,dtype=torch.bool)
    results=[]
    for mask in [seen, tensor([[[1,0],[1,1],[0,1]]]).bool()]:
        _,g0,count=affinities(keys,keys,mask,torch.ones(1,1))
        results.append(g0[0,0,0].tolist())
    assert abs(results[0][0][1]-1)<1.e-10 and results[1][0][2]==0
    s=torch.tensor([[-.2,.2],[0.,0.]])
    beta=torch.tensor([[1.,1.],[0.,0.]])
    _,_,nu,_=project(s,beta,tensor(.2))
    assert nu.tolist()==[0.,1.]
    rx=torch.zeros(1,2,2,3,4,4)
    a,g,j=affinities(rx,rx,torch.ones(1,3,4,dtype=torch.bool),torch.ones(2,2))
    assert g.count_nonzero()==j.count_nonzero()==a.count_nonzero()==0
    # Explicit all-empty and independent two-slot masks.
    pi=torch.zeros(1,2,2,3,3)
    pi[0,1,1,0,2]=.6
    vis=tensor([[[True,True],[True,True],[False,True]]])
    kv=torch.ones(1,2,3,2,8)
    mix,alive,lg=trajectories(pi,1-pi.sum(-1),vis,kv)
    y=attend(torch.zeros(1,2,3,2,4),mix,alive,lg,torch.zeros(2,17))
    assert alive.sum()==1 and y[0,0].count_nonzero()==0
    assert torch.allclose(y[0,1,0],torch.full((2,4),.6/1.000001))
    collapse=[]
    for d in [1.e-2,1.e-5,1.e-9,0.]:
        w=torch.zeros(1,1,2,2,2)
        w[0,0,:,0,1]=tensor([1.,d])
        kv=torch.ones(1,1,2,1,4)
        mix,live,lg=trajectories(w,1-w.sum(-1),torch.ones(1,2,1,dtype=torch.bool),kv)
        q=torch.zeros(1,1,2,1,2)
        bias=torch.zeros(1,17)
        vals=[attend(q,mix,live,l,bias)[0,0,0,0,0].item() for l in (lg*0,lg)]
        assert abs(vals[1]-(1+d*d)/((1+d)*(1+eps)))<1.e-12
        collapse.append([d,*vals])
    return dict(coupled=coupled,sign_overlap=results,tiny_slot=collapse,reentry=torch.stack(hist).tolist(),copies_full_vs_diagonal=dups)


def gradients():
    def fn(u,k,c):
        return solve(u, (k@k.T).square(), c)[:2]
    ok = []
    for gain,c in [(.15,1.5),(.76,.5)]:
        args=(torch.full((3,4),gain)+torch.rand(3,4)*.06, torch.eye(4)+torch.rand(4,4)*.1, torch.tensor(c))
        ok.append(torch.autograd.gradcheck(fn,tuple(v.requires_grad_() for v in args),eps=1.e-6,atol=1.e-6))
    for delta in [-1.e-5,1.e-5]:
        probe=(torch.tensor([1.,.5+delta]), torch.ones(2), torch.tensor(.5))
        ok.append(torch.autograd.gradcheck(lambda r,b,g:project(r,b,g)[1],
                  tuple(v.requires_grad_() for v in probe),eps=1.e-7,atol=1.e-6))
    mod=GainSRSA(8,2,2)
    q=torch.ones(1,4,3,dtype=torch.bool)
    vis=q.clone()
    vis[0,0,1]=False
    vis[0,3,:]=False
    z,r=[torch.randn(1,4,3,8,requires_grad=True) for _ in range(2)]
    ok.append(torch.autograd.gradcheck(lambda x,h:mod(x,h,q,vis),(z,r),fast_mode=True))
    for case in ['single','missing','reject']:
        a,b,m,v=z,r,q,vis
        if case=='single':
            a,b,m,v=[x[:,:1] for x in (z,r,q,vis)]
        if case=='missing':
            v=vis & False
        if case=='reject':
            with torch.no_grad():
                mod.eta.fill_(12.)
        mod.zero_grad()
        val=mod(a,b,m,v)
        assert val.eq(0).all()
        val.sum().backward()
        assert all(p.grad is not None and p.grad.eq(0).all() for p in mod.parameters())
    return ok


if __name__=='__main__':
    print(json.dumps(dict(seed=17,torch=torch.__version__,numpy=np.__version__,mm=study(),
                          special=special(),gradcheck=gradients()),indent=2))
