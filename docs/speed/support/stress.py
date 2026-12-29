from bench import np, torch, old, fast, bench, sys
with torch.inference_mode():
    rng=np.random.default_rng(123)
    lengths=[33,66,67,80,95,96,97,104,120,128,153,191,192,256,257,289,415,512,513,545,640,768,769,960,1023,1024,1025,1216,1454,1536,1537,2048,2193,3065,3370,4100,6504,8191,8192,8193,9924,12477,17177,33533,52467]
    for j,l in enumerate(lengths):
        c=[2,3,4,7][j%4]
        x=rng.normal(size=(l,c)).astype('f')
        if j%3==1:
            x[::3,:]=0
        if j%5==3:
            x[:,0]=1
        if j%5==1:
            x=np.asfortranarray(x)
        bench(x,'stress',n=1)
