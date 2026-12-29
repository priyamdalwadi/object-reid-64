"""Category-disjoint development on ABO. Run from CameraLab."""
from look_data import split,read,subset,encoder
from lookalikes import fit,np,StandardScaler,save,ROOT,threadpool_limits


def scores(z,k):
    n=z.shape[1]
    ids=(np.arange(n)[:,None]+np.arange(n))%n
    probe=np.repeat(ids,2,axis=1)
    s=z[(2*probe+np.arange(2*n)%2)[:,:,None],ids[:,None,:22]]
    assert s.shape==(n,2*n,22) and np.isfinite(s).all()
    mask=probe[:,:,None]!=ids[:,None,:22]
    assert mask.sum()==n*(2*n*22-44)
    order=np.argsort(s,axis=2,kind='stable')
    top,second=order[:,:,-1],order[:,:,-2]
    assert np.array_equal(s.max(2),np.take_along_axis(s,top[:,:,None],2)[:,:,0])
    gap=np.take_along_axis(s,top[:,:,None],2)[:,:,0]-np.take_along_axis(s,second[:,:,None],2)[:,:,0]
    if k:
        adjusted=np.empty_like(s)
        for j in range(22):
            other=np.sort(np.delete(s,j,axis=2),axis=2)
            adjusted[:,:,j]=s[:,:,j]-other[:,:,-1-k:-1].mean(2)
        s=adjusted
        assert np.array_equal(order[:,:,-2:],np.argsort(s,axis=2,kind='stable')[:,:,-2:])
        assert np.allclose(np.diff(np.sort(s,axis=2)[:,:,-2:],axis=2)[:,:,0],gap)
    leader=s.max(2)
    confidence=np.where(gap>0,leader+.5*gap,-np.inf)
    right=(top[:,:44]==np.arange(44)//2)&(gap[:,:44]>0)
    return s,mask,confidence,right,probe


def main():
    order,families,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    data=read('opposite')
    def fetch(ix):
        return subset(data,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    rows=[]
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(families[keep,:80].ravel())&set(families[omit,80:].ravel())
        train=fetch(order[keep,:40])
        inputs=encoder(train)
        x=inputs(train)
        scale=StandardScaler().fit(x.reshape(-1,15))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'within',None)
        cal=[design(inputs(fetch(order[i,40:80])))@w for i in keep]
        test={i:design(inputs(fetch(order[i,80:])))@w for i in omit}
        standalone={}
        for k in (0,20,4):
            group=[scores(v,k) for v in cal]
            p=np.concatenate([s[m] for s,m,*_ in group])
            h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in group),np.inf)
            t=np.nextafter(np.sort(p)[-1-len(p)//500],np.inf)
            assert (p>=t).sum()<=len(p)//500 and np.isfinite(h)
            for i,z in test.items():
                s,m,c,right,probe=scores(z,k)
                accept=(s.max(2)>=t)&(c>=h)
                for scope,n in [('first',1),('all',42)]:
                    hits=accept[:n,:44]&right[:n]
                    err=accept[:n,44:]
                    fp=(s[:n][m[:n]]>=t).sum()
                    if not k:
                        standalone[i,scope]=fp
                    rows.append(dict(panel=i,k=k,scope=scope,t=t,h=h,correct=hits.sum(),
                         known=44*n,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                         rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),
                         unknown=err.sum(),absent=40*n,ever=len(set(probe[:n,44:][err])),
                         standalone=standalone[i,scope],gallery_false=fp,pairs=m[:n].sum()))
    assert len(rows)==36
    save(ROOT/'gallery-center.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
