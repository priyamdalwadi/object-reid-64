"""Single-query CPU scoring. Synthetic mode requires only NumPy and threadpoolctl."""
import argparse, json, platform, time, tracemalloc
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info

def decode(x):
    return np.unpackbits(x,axis=-1).astype('f')*2-1

def score(q,h,c,r,refs,*,chroma4=False):
    g=decode(r[:,:48])
    if chroma4:
        packed=r[:,48:56]
        z=np.stack((packed>>4,packed&15),axis=-1).reshape(len(r),16).astype(float)
    else:
        z=np.unpackbits(r[:,48:60],axis=-1).reshape(len(r),16,6)@(2.**np.arange(6))
    z=z/np.linalg.norm(z,axis=-1,keepdims=True)
    color=1-np.sqrt(np.maximum(0,1-np.sqrt(h)@z.T))
    lo,hi=np.split(r[:,60:]/255,2,axis=-1)
    out=.75*(q@g.T)+.25*color-.5*np.abs(c-np.clip(c,lo,hi)).sum(-1)
    for (u,v),w in zip(refs,[.1,.2]):
        a=(q@v.T).reshape(-1,12).max(-1)
        b=(g@u.T).reshape(len(r),-1,12).max(-1)
        out-=w*np.minimum(a,b).max(-1)
    return out

def fixture(real):
    if real:
        from validate41 import NEW,measurements,banks,records,matcher,ROOT
        c=measurements(np.load(ROOT/'cue41.npy')[:20],'top')
        q,h,r,blank,_=records(NEW[:20],c)
        assert not blank.any()
        expected=next(m for d,m in matcher(q,h,r,c,blank) if d==160)
        refs=banks(True)
    else:
        rng=np.random.default_rng(44)
        def rand(n):
            a=rng.standard_normal((n,72,384)).astype('f')
            return a/np.abs(a).sum(-1,keepdims=True)
        def codes(n,width):
            return rng.integers(0,256,(n,72,width),dtype=np.uint8)
        q=rand(20)
        h=rng.dirichlet(np.ones(16),size=(20,72))
        c=rng.random((20,72,2))
        r=codes(20,64)
        r[:,:,60:]=np.sort(r[:,:,60:].reshape(20,72,2,2),axis=2).reshape(20,72,4)
        refs=[(rand(n)[:,::6],codes(n,48)[:,::6]) for n in [54,60]]
        expected=None
    refs=[(np.ascontiguousarray(u.reshape(-1,384)),decode(v.reshape(-1,48))) for u,v in refs]
    return q,h,c,r,refs,expected

def measure(real=False,n=200):
    q,h,c,r,refs,expected=fixture(real)
    results=[]
    for k in (2,12,20):
        def call(t):
            j=t%72
            i=(j+32)%72
            a=t%20
            return score(q[a,i],h[a,i],c[a,i],r[:k,j],refs)
        diff=None
        if expected is not None:
            from validate41 import T
            def winner(v):
                return v.argmax() if v.max()>=T and (v==v.max()).sum()==1 else -1
            diff=0.
            for t in range(360):
                actual=call(t)
                full=expected[t%72,t%20,:k]
                diff=max(diff,float(np.max(abs(actual-full))))
                assert winner(actual)==winner(full)
            assert diff<1e-6,diff
        for t in range(20):call(t)
        elapsed=[]
        for t in range(n):
            start=time.perf_counter_ns()
            call(t)
            elapsed.append((time.perf_counter_ns()-start)/1e6)
        tracemalloc.start()
        call(0)
        peak=tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        results.append(dict(gallery=k,payload_bytes=k*64,median_ms=float(np.median(elapsed)),
                       p95_ms=float(np.percentile(elapsed,95)),traced_peak_bytes=peak,
                       max_score_delta=diff))
    return dict(mode='real' if real else 'synthetic',platform=platform.system(),arch=platform.machine(),
                cpu=platform.processor(),numpy=np.__version__,iterations=n,
                blas=[(x['internal_api'],x['num_threads']) for x in threadpool_info()],
                decoded_shared_bytes=sum(u.nbytes+v.nbytes for u,v in refs),results=results)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--real',action='store_true')
    parser.add_argument('--iterations',type=int,default=200)
    args=parser.parse_args()
    if args.real:
        import validate41
    with threadpool_limits(1):
        print(json.dumps(measure(args.real,args.iterations),indent=2))
