"""CameraLab after pose_fold. Shared reference features for pair verification."""
from pose_fold import (split,coverage,table,read,subset,datasets,np,save,ROOT,
                       StandardScaler,scores,evaluate,threadpool_limits,encoder,rotate,ANGLES)
from lookalikes import fit

from record64 import encode,compare
from turn import pack
import csv


def decode(blob):
    return np.frombuffer(blob,'u1').reshape(-1,64)


def profiles(query,gallery,bank):
    q,g,r=map(decode,[query,gallery,bank])
    a=np.vstack([q,g])
    neural=[]
    for sl in [slice(32),slice(32,48)]:
        def bits(v):
            return np.unpackbits(v[:,sl],axis=1).astype(float)*2-1
        u=bits(a)
        neural.append(u@bits(r).T/u.shape[1])
    u=np.stack(neural,axis=-1)
    v=a[:,48:].reshape(-1,4,4).astype(float)
    w=r[:,48:].reshape(-1,4,4).astype(float)
    dist=-np.log1p(abs(v[:,None]-w[None]))
    mask=(v[:,None,:,0]>0)&(w[None,:,:,0]>0)
    n=len(q)
    parts=[]
    for i in range(0,n,8):
        k=slice(i,min(n,i+8))
        valid=mask[k,None]&mask[None,n:]
        num=valid.sum(3)
        ok=np.broadcast_to((num>0)[...,None],num.shape+(6,)).copy()
        ok[:,:,:,:2]=True
        def side(x,d):
            lab=(d*valid[...,None]).sum(3)/np.maximum(1,num[...,None])
            return np.concatenate([np.broadcast_to(x,lab.shape[:-1]+(2,)),lab],axis=3)
        left=side(u[k,None],dist[k,None])
        right=side(u[None,n:],dist[None,n:])
        count=np.maximum(ok.sum(2),1)
        def centered(x):
            return (x-((x*ok).sum(2)/count)[:,:,None])*ok
        b,c=map(centered,[left,right])
        den=np.sqrt((b*b).sum(2)*(c*c).sum(2))
        corr=np.divide((b*c).sum(2),den,out=np.zeros_like(den),where=den>1e-12)
        delta=(abs(left-right)*ok).sum(2)/count
        parts.append(np.dstack([corr,delta]))
    result=np.vstack(parts)
    assert np.isfinite(result).all() and abs(result[:,:,:6]).max()<1.000001
    return result


def run():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    refs=[]
    cal=[fetch(ix[40:80]) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,ref,d,_ in datasets():
        if i>=6:
            refs.append(ref)
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    assert sum(r['role']=='ref' and int(r['n'])==12 for r in audit)==4
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    bank=b''.join(pack(model,r,2) for r in refs)
    assert len(bank)==3072
    sample=profiles(bank[:640],bank[640:1280],bank)
    rev=decode(bank)[::-1].tobytes()
    assert np.allclose(sample,profiles(bank[640:1280],bank[:640],rev).transpose(1,0,2))
    def base(d):
        blob=pack(model,d,2)
        q=subset(d,slice(1,None,2))
        assert len(blob)==16*len(d['lab'])
        return np.dstack([compare(model,blob,q)[1],profiles(encode(model,q),blob,bank)])
    x=base(train)
    calibration=list(map(base,cal))
    panels={k:base(d) for k,d in test.items()}
    rows=[]
    for arm,cols in [('base',slice(15)),('correlation',slice(21)),
                     ('difference',np.r_[0:15,21:27]),('both',slice(27))]:
        def select(v):
            return np.ascontiguousarray(v[:,:,cols])
        f=select(x)
        scale=StandardScaler().fit(f.reshape(-1,f.shape[-1]))
        def design(v):
            return np.dstack([(select(v)-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        blocks=[scores(design(v)@w,0) for v in calibration]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for (group,cat,angle),v in panels.items():
            mat=design(v)
            z=mat@w
            for row in evaluate(z,t,h):
                if arm=='base':
                    prior,=[r for r in table('pose-fold') if r['fit']==r['cal']=='1' and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==.08585870779414241 and h==6.663939191081735
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
    assert len(rows)==176
    save(ROOT/'anchor-profile.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
