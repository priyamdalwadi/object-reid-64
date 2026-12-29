"""Collaborative representation on the current 22 fingerprints only."""
from neighbor_profile import np,run,save,ROOT,threadpool_limits
from time import perf_counter


def solve(g,y,win,ridge):
    n=len(g)
    center=g.mean(0)
    x=g-center
    y=y-center
    gram=x@x.T+ridge*np.eye(n)
    inv=np.linalg.inv(gram)
    weights=(y@x.T)@inv
    residual=np.linalg.norm(y-weights@x,axis=1)
    leader=weights[np.arange(len(win)),win]
    rival=np.where(np.arange(n)==win[:,None],-np.inf,weights).max(1)
    increase=leader**2/inv.diagonal()[win]
    assert increase.min()>=0
    return np.column_stack([leader,leader-rival,residual,increase]),weights,residual


def extractor(ridge,stats):
    def features(v,buf,q):
        start=perf_counter()
        s,_,_,_,probe=v
        n=len(s)
        win=s.argmax(2)
        idx=2*probe+np.arange(2*n)%2
        results=[]
        for a,b in [(0,23),(32,48)]:
            bits=2*np.unpackbits(buf[:,a:b],axis=1).astype(float)-1
            bits/=np.sqrt(bits.shape[1])
            query=q[:,:184] if a==0 else q[:,192:320]
            query=query/np.linalg.norm(query,axis=1,keepdims=True)
            profiles=[]
            for i in range(n):
                g=bits[(i+np.arange(22))%n]
                y=query[idx[i]]
                val,w,r=solve(g,y,win[i],ridge)
                profiles.append(val)
                stats['peak']=max(stats['peak'],abs(w).max())
                if i==0:
                    # Directly refit every probe in the first gallery per block.
                    mid=g.mean(0)
                    obj=r**2+ridge*(w*w).sum(1)
                    for j in range(22):
                        ix=win[i]==j
                        if ix.any():
                            x=np.delete(g-mid,j,axis=0)
                            z=y[ix]-mid
                            u=np.linalg.solve(x@x.T+ridge*np.eye(21),x@z.T).T
                            smaller=((z-u@x)**2).sum(1)+ridge*(u*u).sum(1)
                            assert np.allclose(smaller-obj[ix],val[ix,3],atol=1e-10,rtol=1e-9)
                            stats['checked']+=int(ix.sum())
                sim=g@g.T
                stats['near']+=int((np.triu(sim,1)>=.90).sum())
                stats['similarity']=max(stats['similarity'],np.triu(sim,1).max())
                stats['pairs']+=231
            results.append(np.stack(profiles))
        stats['searches']+=win.size
        stats['seconds']+=perf_counter()-start
        return np.dstack(results)
    return features


if __name__=='__main__':
    logs=[]
    with threadpool_limits(1):
        for ridge,label in [(1,'one'),(.1,'tenth')]:
            stats=dict(ridge=ridge,peak=0.,checked=0,near=0,pairs=0,similarity=0.,searches=0,seconds=0.)
            run(extractor(ridge,stats),'collab-'+label)
            logs.append(stats)
            print(stats,flush=True)
    save(ROOT/'collab-runtime.csv',logs)
