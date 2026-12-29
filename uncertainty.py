"""Opposing-view uncertainty at fixed record size."""
from signed import (np,BASE,ROOT,csv,save,threadpool_limits,subset,datasets,
                    simulate,report,normalize)
from roles import center,pack
from hue import fit_scores,shifts

WIDTHS={'low':20,'sig':12}


def profiles(z,v):
    return np.concatenate([z.reshape(-1,4,4),v.reshape(-1,4,4)[:,:,:2]],axis=2)


def enroll(ref,d,p,projections=None):
    m=center(subset(ref,slice(0,None,4)),.5)
    if isinstance(projections,dict) and 'pyramid' in projections:
        m=dict(m,pyramid=projections['pyramid'])
        projections=None
    if isinstance(projections,tuple):
        seed,codec=projections
        m=dict(m,codec=codec)
        projections={}
        for k in WIDTHS:
            prev=m[k+'_proj']
            projections[k]=np.random.default_rng(seed).normal(size=prev.shape).astype('f')
            if seed==2026:
                assert np.array_equal(prev,projections[k])
    if projections is not None:
        for key,projection in projections.items():
            name=key+'_proj'
            m[name]=m[name].copy()
            m[name][:,:projection.shape[1]]=projection
    cos=[]
    for k in WIDTHS:
        mu=ref[k][::2].mean(0)
        m[k+'_mean']=mu
        u=normalize(d[k]-mu)
        cos.append((u[::2]*u[1::2]).sum(1))
    duplicate={k:np.repeat(v,2,axis=0) for k,v in d.items()}
    code=np.frombuffer(pack(m,duplicate,2),'u1').reshape(-1,64)
    assert (p>0).all()
    mean=np.rint((p[::2].astype(float)+p[1::2])/2)
    dev=abs(p[::2].astype(float)-p[1::2]).mean(1)
    detail=np.hstack([128+np.rint(127*np.stack(cos,axis=1)),1+np.rint(dev)]).clip(1,255)
    r=np.hstack([code[:,:20],code[:,32:44],mean[:,:,:4].reshape(-1,16),
                 mean[:,:,4:].reshape(-1,8),detail]).astype('u1')
    if 'pyramid' in m:
        from pyramid_codec import encode
        pos=0
        for k in WIDTHS:
            basis,w=m['pyramid'][k]
            mu=m[k+'_mean']
            e=normalize(d[k]-mu).reshape(len(r),2,-1).mean(1)
            if basis is None:
                start=0 if k=='low' else 32
                parent=m[k+'_proj']
                assert parent.shape[1]==(256 if k=='low' else 128)
                r[:,pos:pos+w]=code[:,start:start+w]
                signs=(normalize((e+mu)-mu)@parent)[:,:8*w]>=0
                assert np.array_equal(np.unpackbits(r[:,pos:pos+w],axis=1),signs)
            else:
                r[:,pos:pos+w]=encode(normalize(normalize((e+mu)-mu)@basis),w)
            pos+=w
        assert pos==32
    if m.get('codec','full')!='full':
        pos=0
        for k,w in WIDTHS.items():
            mu=m[k+'_mean']
            e=normalize(d[k]-mu).reshape(len(r),2,-1).mean(1)
            y=normalize((e+mu)-mu)@m[k+'_proj']
            assert np.array_equal(r[:,pos:pos+w],np.packbits(y[:,:8*w]>=0,axis=1))
            y=y[:,:4*w].astype(float)
            rms=np.sqrt((y*y).mean(1,keepdims=True))
            high=(abs(y)>=rms)&(rms>0)&(m['codec']=='two')
            bits=np.hstack([y>=0,high])
            r[:,pos:pos+w]=np.packbits(bits,axis=1)
            assert np.array_equal(bits,np.unpackbits(r[:,pos:pos+w],axis=1))
            pos+=w
    assert r.shape==(len(p)//2,64)
    for k in WIDTHS:
        m[k+'_mean']=ref[k][1::2].mean(0)
    padded=r.copy()
    padded[:,56:]=0
    return m,r.tobytes(),padded.tobytes()


def compare(m,blob,q,p,mode):
    r=np.frombuffer(blob,'u1').reshape(-1,64)
    pos=0
    terms=[]
    for k,w in WIDTHS.items():
        if 'pyramid' in m:
            from pyramid_codec import decode
            basis,w=m['pyramid'][k]
            if basis is not None:
                if m.get('bank_projected'):
                    u=normalize(q[k])
                else:
                    u=normalize(normalize(q[k]-m[k+'_mean'])@basis)
                terms.append(u.astype(float)@normalize(decode(r[:,pos:pos+w]).astype(float)).T)
                pos+=w
                continue
        signs=np.unpackbits(r[:,pos:pos+w],axis=1).astype(float)*2-1
        width=8*w if m.get('codec','full')=='full' else 4*w
        u=normalize(normalize(q[k]-m[k+'_mean'])@m[k+'_proj'][:,:width])
        if 'decode_steps' in m:
            from sign_decode import recover
            assert width==8*w
            decoded=recover(signs,m[k+'_span'],m['decode_steps'])
            terms.append(u.astype(float)@decoded.T)
        elif width==8*w:
            terms.append(u.astype(float)@signs.T/np.sqrt(width))
        else:
            polarity,magnitude=np.split(signs,2,axis=1)
            assert m['codec']=='two' or (magnitude==-1).all()
            terms.append(u.astype(float)@normalize(polarity*(1+.5*magnitude)).T)
        pos+=w
    neural=np.dstack(terms)
    target=np.concatenate([r[:,32:48].reshape(-1,4,4),r[:,48:56].reshape(-1,4,2)],axis=2)
    assert (p>0).all()
    delta=abs(p[:,None].astype(float)-target[None]).mean(2)
    x=np.dstack([neural,np.log1p(delta)])
    if mode=='control':
        assert not r[:,56:].any()
        return x
    assert (r[:,56:]>0).all()
    cos=(r[:,56:58].astype(float)-128)/127
    dev=r[:,58:].astype(float)-1
    if mode=='compensate':
        scale=np.sqrt((1+cos)/2).clip(.5)
        return np.dstack([(neural/scale).clip(-1,1),np.log1p((delta-.5*dev).clip(0))])
    f=np.broadcast_to(np.hstack([cos,np.log1p(dev)]),x.shape)
    return np.dstack([x,f,x*f] if mode=='interaction' else [x,f])


def stratify(mode,i,c,s,t,h,group):
    out=np.zeros((4,4),int)
    for g,u,a,b in shifts(s):
        v=np.vstack([a,b])
        left,right=np.sort(v,axis=1)[:,-2:].T
        ok=(right>left)&(right>=t)&(right+.5*(right-left)>=h)
        w=g[v.argmax(1)]
        y=g.repeat(2)
        kg=group[y]
        ug=group[w[44:]]
        for j,bins in enumerate([kg,kg[ok[:44]&(w[:44]==y)],ug,ug[ok[44:]]]):
            out[:,j]+=np.bincount(bins,minlength=4)
    return [dict(mode=mode,panel=i,category=c,quartile=k+1,known=n,correct=a,absent=b,unknown=d)
            for k,(n,a,b,d) in enumerate(out)]


def run():
    old={(int(r['panel']),int(r['shift'])):r for r in csv.DictReader((BASE/'hue-shifts.csv').open())
         if r['mode']=='color'}
    cache=np.load(ROOT/'signed.npz')
    bank=[]
    groups={}
    for i,c,ref,d,z in datasets():
        p=profiles(z,cache['arr_'+str(i)])
        m,blob,pad=enroll(ref,subset(d,slice(0,None,2)),p[::2])
        r=np.frombuffer(blob,'u1').reshape(-1,64)
        order=np.argsort(-r[:,56:58].mean(1),kind='stable')
        groups[i]=np.argsort(order)*4//len(order)
        bank.append((i,c,m,blob,pad,subset(d,slice(1,None,2)),p[1::2]))
    rows=[]
    summary=[]
    strata=[]
    for mode in ['control','spread','interaction','compensate']:
        panels=[(i,c,compare(m,pad if mode=='control' else blob,q,p,mode))
                for i,c,m,blob,pad,q,p in bank]
        group=[]
        for i,c,s,t,h in fit_scores(panels):
            rr,_,_=simulate(s,i,c,t,h)
            if mode=='control':
                for r in rr:
                    prev=old[i,r['shift']]
                    assert all(r[k]==int(prev[k]) for k in list(r)[3:])
            part=stratify(mode,i,c,s,t,h,groups[i])
            for k in ['correct','known','unknown','absent']:
                assert sum(r[k] for r in part)==sum(r[k] for r in rr)
            strata.extend(part)
            group.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
        rows.extend(group)
        summary.extend(report(group))
    for name,data in [('summary',summary),('strata',strata),('shifts',rows)]:
        save(ROOT/('uncertainty-'+name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
