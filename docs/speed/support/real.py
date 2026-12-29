from bench import bench, np, pd, os, torch, Path
from shifted_attention.evaluation import mr_trace as mr
mr.support_scores=lambda x,native,*,device: native
with torch.inference_mode():
    rng=np.random.default_rng(24)
    for length,c in [(66,2),(67,5),(400,9),(699,2),(1234,12),(1535,1),(1536,5),(2099,11),(3102,4),(4901,10),(8193,4),(12001,8),(22000,3),(50000,1)]:
        x=rng.normal(size=(length,c)).astype('f')
        if c>1:x[:,0]=1
        if c>2:x[::2,1]=0
        bench(x,"noise",n=1)
    for split,name in [('U','003_NAB'),('M','040_GHL')]:
        p=next((Path(os.environ['BENCHMARKS'])/('TSB-AD-'+split)).glob(name+'*.csv'))
        x=pd.read_csv(p).dropna().values[:,:-1].astype(np.float32)
        for length in (2048,8192,24579):
            xx=x[:length]
            native=mr.score(xx,device='cuda')
            bench(xx,name,native=native)
