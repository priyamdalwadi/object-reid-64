"""From CameraLab after category_drop."""
from category_drop import (source_check,split,calibration,threadpool_limits,CATS,run,
                           grouped,np,table,save,ROOT)


def density(entry):
    buf=np.frombuffer(entry[2]['blob'],'u1').reshape(-1,64)
    x=np.unpackbits(np.c_[buf[:,:23],buf[:,32:48]],axis=1).astype(float)*2-1
    assert x.shape[1]==312
    sim=x@x.T/312
    np.fill_diagonal(sim,-2)
    i=(np.arange(len(x))[:,None]+np.arange(22))%len(x)
    return np.median(sim[i[:,:,None],i[:,None,:]].max(2),axis=1)


def adjust(v,delta,w):
    s,m,c,right,probe=v
    a=s-w*delta[:,0,None,None]
    assert np.array_equal(s.argmax(2),a.argmax(2))
    assert np.allclose(np.diff(s,axis=2),np.diff(a,axis=2))
    return a,m,c-w*delta[:,1,None],right,probe


def observe(fold,omit,cb,tests,cal,panels):
    x=np.stack(list(map(density,cal)))
    assert x.shape==(24,40)
    y=np.stack([np.column_stack([np.median(s[~m].reshape(40,44),1),
                                 np.median(c[:,44:],1)]) for s,m,c,_,_ in cb])
    shifts=np.empty_like(y)
    for j in range(7):
        keep=np.arange(24)%6!=j
        v=x[keep].ravel()
        a=v-v.mean()
        b=a@y[keep].reshape(-1,2)/(a@a)
        assert np.isfinite(b).all()
        shifts[~keep]=(x[~keep]-v.mean())[:,:,None]*b
        audit.append(dict(fold=fold,omit=omit,excluded=j if j<6 else 'none',
                          mean=v.mean(),low=v.min(),high=v.max(),raw=b[0],confidence=b[1]))
    for w in [0,.5,1]:
        hits,neg,raw,t,h=grouped([adjust(q,d,w) for q,d in zip(cb,shifts)])[2]
        for k,q in tests.items():
            cat,start=k
            if cat!=omit:
                continue
            z=density(panels[k])
            s,m,c,right,_=adjust(q,(z-v.mean())[:,None]*b,w)
            ok=(s.max(2)>=t)&(c>=h)
            for scope,n in [('first',1),('all',len(s))]:
                hit=ok[:n,:44]&right[:n]
                err=ok[:n,44:]
                row=dict(fold=fold,category=cat,start=start,scope=scope,
                         correct=hit.sum(),known=hit.size,unknown=err.sum(),absent=err.size,
                         wrong=(ok[:n,:44]&~right[:n]).sum(),false_pairs=((s[:n]>=t)&m[:n]).sum(),
                         pairs=m[:n].sum())
                if w==0:
                    prior,=[r for r in table('category-drop') if r['arm']=='excluded' and
                        all(str(row[key])==r[key] for key in ['fold','category','start','scope'])]
                    assert all(str(val)==prior[key] for key,val in row.items())
                rows.append(dict(row,weight=w,t=t,h=h,outside=((z[:n]<v.min())|(z[:n]>v.max())).sum(),
                                 galleries=n,cal_hits=hits,cal_unknown=-neg,cal_pairs=-raw))
    print(fold,omit,'complete',flush=True)


if __name__=='__main__':
    rows,audit=[],[]
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        expand=calibration()
        for omit in CATS:
            run(omit,expand,fam,{},[],observe)
        assert len(rows)==192 and len(audit)==56
        save(ROOT/'gallery-density.csv',rows)
        save(ROOT/'gallery-density-audit.csv',audit)
