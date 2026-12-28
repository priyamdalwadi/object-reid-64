import numpy as np
from turn import train_model,pack,ROOT,read,compare,fit,summary,measurements,save,threadpool_limits
from turn_input import load


def geometry(mask):
    y,x=np.nonzero(mask)
    if not len(y):
        return np.zeros(16,dtype='u1')
    lo,hi=np.rint(np.percentile(y,[1,99])).astype(int)
    occ=mask.sum(1)/(x.max()-x.min()+1)
    return np.rint(np.r_[np.array([lo,hi])*254/(len(mask)-1),
                         [254*a.mean() if len(a) else 0 for a in np.array_split(occ[lo:hi+1],14)]])+1


def data(name):
    d=read(name)
    ids=np.loadtxt(ROOT/(name+'.csv'),delimiter=',',dtype=int).T.flatten()
    masks=load(ids)[1]
    d['geo']=np.stack([geometry(m) for m in masks.reshape(-1,144,192)]).astype('u1')
    return d


def rows(d,i):
    return {k:v[i] for k,v in d.items()}


def setup(width):
    m=read('log-base')
    a,b=(30,16) if width==46 else (22,10)
    for k,n in [('low_proj',a),('sig_proj',b)]:
        m[k][:,8*n:]=0
    keep=np.r_[0:a,32:32+b,48:64]
    return m,keep


def gallery(m,keep,d,views,mode):
    compact=np.frombuffer(pack(m,d,views),'u1').reshape(-1,64)[:,keep]
    a=d['geo'].reshape(-1,4,16)[:,::2][:,:views].astype(float)
    g=np.rint(a.sum(1)/np.maximum(1,(a[:,:,:1]>0).sum(1))).astype('u1')
    if mode=='height':
        g[:,1]=np.where(g[:,0]>0,g[:,1]-g[:,0]+1,0)
        g[:,0]=0
    if mode=='shape':
        g[:,:2]=0
    if mode in ('pad','height','position'):
        g[:,2:]=0
    if mode=='pad':
        g[:]=0
    rec=np.hstack([compact,g[:,:64-len(keep)]])
    assert rec.nbytes==len(g)*64
    return rec.tobytes()


def inputs(m,keep,blob,q,mode):
    rec=np.frombuffer(blob,'u1').reshape(-1,64)
    z=np.zeros_like(rec)
    z[:,keep]=rec[:,:len(keep)]
    _,x=compare(m,z.tobytes(),q)
    a=rec[None,:,len(keep):].astype(float)
    b=q['geo'][:,None].astype(float)
    cols=[]
    if mode in ('full','height','position'):
        h=a[:,:,1]-(1 if mode=='height' else a[:,:,0])
        cols.append(abs(h-(b[:,:,1]-b[:,:,0])))
        if mode!='height':
            cols.extend(np.moveaxis(abs(a[:,:,:2]-b[:,:,:2]),2,0))
    if mode in ('full','shape'):
        diff=abs(a[:,:,2:]-b[:,:,2:])
        cols.extend([diff.mean(2),np.median(diff,2),diff.max(2)])
    if not cols:
        return x
    extra=np.stack(cols,2)
    return np.concatenate([x,extra,np.log1p(extra)],2)


def panel_score(d,m,keep,views,mode,pipe=None):
    train=pipe is None
    n=len(d['low'])//4
    blob=gallery(m,keep,d if train else rows(d,slice(88)),views,mode)
    j=np.arange(22,n)
    q=rows(d,slice(1,None,2) if train else np.r_[np.arange(1,88,2),4*j+1+2*(j%2)])
    x=inputs(m,keep,blob,q,mode)
    if train:
        return train_model(x)
    s=pipe.decision_function(x.reshape(-1,x.shape[2])).reshape(x.shape[:2])
    return s[:44],s[44:]


def run():
    d=data('turn-dev')
    p=[rows(d,slice(i*560,(i+1)*560)) for i in range(3)]
    results=[]
    for width in [46,32]:
        m,keep=setup(width)
        for mode in ['pad','height','position']+(['shape','full'] if width==32 else []):
            for views in [1,2]:
                parts=[]
                for i in range(3):
                    args=m,keep,views,mode
                    pipe=panel_score(p[(i+1)%3],*args)
                    cal=panel_score(p[(i+2)%3],*args,pipe)
                    t,g=fit(measurements([cal]),'joint')
                    r=summary([panel_score(p[i],*args,pipe)],t,g)
                    parts.append(r)
                    results.append(dict(width=width,mode=mode,views=views,panel=i,cut=t,gap=g,**r))
                agg={k:sum(a[k] for a in parts) for k in r}
                results.append(dict(width=width,mode=mode,views=views,panel='pooled',cut='',gap='',**agg))
                print(width,mode,views,*(agg[k] for k in ['rank1','correct','unknown','false_pairs']),flush=True)
    save(ROOT/'geometry.csv',results)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
