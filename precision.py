"""Projection and quantization ablation. Float records are diagnostics."""
from side_alignment import (experiment,split,coverage,read,datasets,np,save,ROOT,
                            threadpool_limits,normalize,pack,compare,subset)


def projections():
    gaussian=[]
    orth=[]
    for n in (256,128):
        p=np.random.default_rng(2026).normal(size=(768,n)).astype('f')
        q,r=np.linalg.qr(p.astype(float),mode='reduced')
        signs=np.sign(np.diag(r))
        q=(q*signs).astype('f')
        assert np.allclose(q.T@q,np.eye(n),atol=2e-6)
        assert np.allclose(q@(signs[:,None]*r),p,atol=1e-6)
        gaussian.append(p)
        orth.append(q)
    return gaussian,orth


def factory(train,arm,projs,stats):
    gauss,orth=projs
    m=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    keys=['low','sig']
    for key,p in zip(keys,gauss):
        m[key+'_mean']=train[key].mean(0)
        m[key+'_proj']=p
    basis=gauss if arm.startswith('gauss') else orth
    if arm.startswith('half'):
        basis=[p[:,:p.shape[1]//2].copy() for p in orth]
    if arm=='full_float':
        basis=[None,None]
    floating=arm.endswith('float')
    two=arm=='half_two'

    def project(z,p):
        result=z if p is None else normalize(z@p)
        assert np.allclose(np.linalg.norm(result,axis=1),1)
        return result

    def encode(d):
        fields=[]
        for key,p in zip(keys,basis):
            mu=m[key+'_mean']
            pooled=normalize(d[key][::2]-mu).reshape(-1,2,len(mu)).mean(1)+mu
            y=project(normalize(pooled-mu),p)
            if floating:
                fields.append(np.ascontiguousarray(y,dtype='<f4').view('u1'))
            else:
                fields.append(np.packbits(y>=0,axis=1))
                if two:
                    fields.append(np.packbits(abs(y)>=1/np.sqrt(y.shape[1]),axis=1))
        ref=np.frombuffer(pack(m,d,2),'u1').reshape(-1,64)
        records=np.hstack(fields+[ref[:,48:]])
        if arm=='gauss_sign':
            assert np.array_equal(records,ref)
        size={'full_float':6160,'gauss_float':1552,'orth_float':1552,
              'half_float':784,'half_sign':40}.get(arm,64)
        assert records.nbytes==len(ref)*size
        return records.tobytes(),size

    def inputs(d):
        blob,size=encode(d)
        g=np.frombuffer(blob,'u1').reshape(-1,size)
        q=subset(d,slice(1,None,2))
        # Isolate Lab inputs using only the tail of each serialized record.
        dummy=np.zeros((len(g),64),'u1')
        dummy[:,48:]=g[:,-16:]
        x=compare(m,dummy.tobytes(),q)[1]
        cursor=0
        for j,(key,p) in enumerate(zip(keys,basis)):
            width=768 if p is None else p.shape[1]
            if floating:
                y=g[:,cursor:cursor+4*width].copy().view('<f4').astype(float)
                cursor+=4*width
            else:
                n=width//8
                y=2*np.unpackbits(g[:,cursor:cursor+n],axis=1).astype(float)-1
                cursor+=n
                if two:
                    y*=.5+np.unpackbits(g[:,cursor:cursor+n],axis=1)
                    cursor+=n
                    y=normalize(y)
            mu=m[key+'_mean']
            z=normalize(q[key]-mu)
            dot=project(z,p).astype(float)@y.T
            if not floating and not two:
                dot/=np.sqrt(width)
            x[:,:,j]=dot
            # The full vectors below are used for error measurements only.
            pooled=normalize(d[key][::2]-mu).reshape(-1,2,len(mu)).mean(1)+mu
            err=dot-z.astype(float)@normalize(pooled-mu).astype(float).T
            same=np.arange(len(dot))[:,None]//2==np.arange(len(g))
            stats.append(dict(arm=arm,batch=len(stats)//2%17,branch=key,record=size,
                              projection=0 if p is None else p.nbytes,
                              mate_rmse=np.sqrt(np.mean(err[same]**2)),
                              other_rmse=np.sqrt(np.mean(err[~same]**2))))
        assert cursor==size-16 and np.isfinite(x).all() and (x[:,:,-1]>0).all()
        if arm=='gauss_sign':
            assert np.array_equal(x,compare(m,blob,q)[1])
        return x
    return inputs


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    panels=[('original',old,old['lab'][:,None])]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            assert len(clean[cat])*4==len(d['lab'])
            panels.append((cat,d,d['lab'][:,None]))
    p=projections()
    rows=[]
    stats=[]
    ref=experiment(order,panels,0,'gauss_sign')
    for arm in ['gauss_sign','orth_sign','half_sign','half_two',
                'full_float','gauss_float','orth_float','half_float']:
        def build(train):
            return factory(train,arm,p,stats)
        result=experiment(order,panels,0,arm,build)
        if arm=='gauss_sign':
            assert result==ref
        rows.extend(result)
    assert len(stats)==8*17*2
    save(ROOT/'precision-study.csv',rows)
    save(ROOT/'precision-stats.csv',stats)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
