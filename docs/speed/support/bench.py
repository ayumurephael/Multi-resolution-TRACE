import os,time,torch,numpy as np,pandas as pd,json,sys,hashlib,gc,statistics
from pathlib import Path
import old, final as fast
torch.manual_seed(17)
torch.set_num_threads(1)
assert torch.cuda.mem_get_info()[0]>16*2**30
torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
print(torch.cuda.get_device_name(0),torch.__version__,torch.cuda.mem_get_info())
def run(obj,x,native):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    y=obj.support_scores(x,native,device='cuda')
    torch.cuda.synchronize()
    return y,time.perf_counter()-start,torch.cuda.max_memory_allocated()/2**20
def bench(x,tag,native=None,n=4):
    if native is None:native=np.random.default_rng(15).normal(size=len(x))
    timers=[];memory=[];diff=[];count=[];hashes=[]
    for k in range(n):
        if k%2:
            b,tb,mb=run(fast,x,native)
            a,ta,ma=run(old,x,native)
        else:
            a,ta,ma=run(old,x,native)
            b,tb,mb=run(fast,x,native)
        timers.append((ta,tb));memory.append((ma,mb));diff.append(float(np.max(np.abs(a-b))));count.append(int(np.sum(a!=b)))
        hashes.append((hashlib.sha256(a.tobytes()).hexdigest(),hashlib.sha256(b.tobytes()).hexdigest()))
    ta,tb=np.median(timers[1:] or timers,axis=0)
    print(tag,x.shape,round(ta,6),round(tb,6),round(ta/tb,2),max(diff),max(count),np.max(memory,axis=0).round())
    with open(sys.argv[1],'a')as g:
        g.write(json.dumps(dict(name=tag,shape=x.shape,timers=timers,peak_mib=memory,abs_max=diff,mismatches=count,hashes=hashes,seconds_reference=ta,seconds_candidate=tb,speedup=ta/tb))+'\n')
if __name__=='__main__':
    with torch.inference_mode():
        for split,name in [('U','003_NAB'),('M','040_GHL')]:
            p=next((Path(os.environ['BENCHMARKS'])/('TSB-AD-'+split)).glob(name+'*.csv'))
            x=pd.read_csv(p).dropna().values[:,:-1].astype(np.float32)
            for length in (2048,8192):
                bench(x[:length],name)
            if split=='M':
                bench(x[:24579],name)
        rng=np.random.default_rng(24)
        for length,c in [(66,2),(67,5),(400,9),(699,2),(1234,12),(1535,1),(1536,5),(2099,11),(3102,4),(4901,10),(8193,4),(12001,8),(22000,3),(50000,1)]:
            x=rng.normal(size=(length,c)).astype('f')
            if c>1:x[:,0]=1
            if c>2:x[::2,1]=0
            bench(x,"noise",n=1)
