"""Six-byte texture variants. Run after texture_extract.py."""
from nuisance import (np,ROOT,save,threadpool_limits,datasets,profiles,transform,
                      enroll,compare,adjust,subset,evaluate,verify)


def mean_valid(x,axis):
    n=np.isfinite(x).sum(axis)
    return np.where(n,np.nansum(x,axis)/np.maximum(1,n),np.nan)


def quant(x,bits):
    levels=2**bits-2
    assert np.all(np.isnan(x)|((x>=0)&(x<=1)))
    return np.where(np.isnan(x),0,1+np.rint(x*levels)).astype('u1')


def unpack(x,bits):
    return np.where(x>0,(x.astype(float)-1)/(2**bits-2),np.nan)


def insert(blob,means,mode):
    r=np.frombuffer(blob,'u1').reshape(-1,64).copy()
    r[:,58:]=0
    if mode=='pattern8':
        r[:,58:]=quant(means[:,:6],8)
    if mode=='neighbor8':
        r[:,58:]=quant(means[:,6:],8)
    if mode in ['pattern4','both']:
        r[:,58:]|=quant(means[:,:6],4)<<4
    if mode in ['neighbor4','both']:
        r[:,58:]|=quant(means[:,6:],4)
    out=r.tobytes()
    assert len(out)==64*len(means)
    assert np.array_equal(np.frombuffer(out,'u1').reshape(-1,64),r)
    return out


def distances(blob,probe,mode):
    code=np.frombuffer(blob,'u1').reshape(-1,64)[:,58:]
    extra=[]
    if mode in ['pattern4','pattern8','both']:
        a=unpack(code,8) if mode=='pattern8' else unpack(code>>4,4)
        a=a/np.maximum(a.sum(1,keepdims=True),1e-12)
        b=probe[:,:6]
        d=np.sqrt(.5*((np.sqrt(a)[None]-np.sqrt(b)[:,None])**2).sum(2))
        extra.append(np.nan_to_num(d))
    if mode in ['neighbor4','neighbor8','both']:
        a=unpack(code,8) if mode=='neighbor8' else unpack(code&15,4)
        d=abs(a[None]-probe[:,None,6:]).reshape(len(probe),len(code),3,2)
        extra.append(np.nan_to_num(mean_valid(d,2)))
    return extra


def run():
    source=np.load(ROOT/'texture.npz')
    colors=np.load(ROOT/'signed.npz')
    bank=[]
    audit=[]
    for i,c,ref,d,z in datasets():
        p=profiles(z,colors['arr_'+str(i)])
        a,_=transform(ref,d,4,.5)
        m,blob,pad=enroll(ref,subset(a,slice(0,None,2)),p[::2])
        raw=compare(m,pad,subset(a,slice(1,None,2)),p[1::2],'control')
        x=adjust(raw,blob,2,0)
        v=source['arr_'+str(i)]
        means=mean_valid(v[::2].reshape(-1,2,12),1)
        bank.append((i,c,x,raw,blob,means,v[1::2]))
        for name,start in [('pattern',0),('neighbor',6)]:
            f=means[:,start:start+6]
            for bits in [4,8]:
                q=quant(f,bits)
                delta=abs(unpack(q,bits)-f)
                audit.append(dict(panel=i,category=c,feature=name,bits=bits,
                                  missing_images=int(np.isnan(v[:,start:start+6]).any(1).sum()),
                                  missing_codes=int(np.isnan(f).sum()),objects=len(f),
                                  distinct=len(np.unique(q,axis=0)),mae=np.nanmean(delta)))
    rows=[]
    summary=[]
    for mode in ['pad','pattern8','neighbor8','pattern4','neighbor4','both']:
        panels=[]
        for i,c,x,raw,blob,means,probe in bank:
            record=insert(blob,means,mode)
            core=adjust(raw,record,2,0)
            assert np.array_equal(core,x)
            terms=distances(record,probe,mode)
            if mode=='both':
                checks=[distances(insert(blob,means,k),probe,k)[0] for k in ['pattern4','neighbor4']]
                assert all(np.array_equal(a,b) for a,b in zip(terms,checks))
            panels.append((i,c,np.dstack([core]+terms)))
        detail,counts=evaluate(mode,panels)
        if mode=='pad':
            verify(counts,'project4x0.5','nuisance-summary.csv')
        rows.extend(detail)
        summary.extend(counts)
    for name,data in [('summary',summary),('shifts',rows),('audit',audit)]:
        save(ROOT/('texture-'+name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
