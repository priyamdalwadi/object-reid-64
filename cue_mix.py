"""Condition an unchanged 64-byte comparison on observed appearance summaries."""
from fixed_transfer import (coverage,split,read,subset,encoder,panel_fit,StandardScaler,
                            table,datasets,scores,evaluate,np,save,ROOT,threadpool_limits)
from look_data import pack,compare
from gate_limit import limit


def summarize(fields):
    v=fields.reshape(-1,4,4).astype(float)
    ok=v[:,:,0]>0
    n=ok.sum(1)
    def mean(x):
        return (x*ok).sum(1)/np.maximum(1,n)
    light=v[:,:,0]
    sd=np.sqrt(mean((light-mean(light)[:,None])**2))
    chroma=np.sqrt(mean(((v[:,:,1:3]-128.5)**2).sum(2)))
    y=np.column_stack([mean(v[:,:,3]),sd,chroma])
    y[n==0]=np.nan
    return y


def prepare():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    original=encoder(train)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    def raw(d):
        record=pack(model,d,2)
        assert len(record)==64*(len(d['lab'])//4)
        q=subset(d,slice(1,None,2))
        x=compare(model,record,q)[1]
        assert np.array_equal(x,original(d))
        return x,summarize(q['lab']),summarize(np.frombuffer(record,'u1').reshape(-1,64)[:,48:])
    x,a,b=raw(train)
    assert a.shape==(480,3) and b.shape==(240,3)
    standard=StandardScaler().fit(x.reshape(-1,15))
    scales=[StandardScaler().fit(v) for v in (a,b)]
    drift=[]
    def inputs(name,d):
        x,a,b=raw(d)
        z=(x-standard.mean_)/standard.scale_
        aux=[]
        for role,v,s in zip(['query','gallery'],[a,b],scales):
            w=np.nan_to_num(s.transform(v))
            assert np.isfinite(w).all()
            drift.append(dict(panel=name,role=role,n=len(v),missing=np.isnan(v[:,0]).sum(),
                              edge=w[:,0].mean(),light=w[:,1].mean(),chroma=w[:,2].mean()))
            aux.append(.5*np.tanh(w))
        return z,*aux
    fit=inputs('train',train)
    cal=[inputs('cal'+str(i),fetch(ix[40:80])) for i,ix in enumerate(order)]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat]=inputs(cat,fetch(order[i,80:]))
    for i,cat,_,d,_ in datasets():
        if i>=6:
            assert len(d['lab'])==4*len(clean[cat])
            test['extra',cat]=inputs(cat,d)
    save(ROOT/'cue-mix-drift.csv',drift)
    return fit,cal,test


def design(batch,arm):
    z,q,g=batch
    parts=[z]
    for key,v in [('query',q[:,None,:]),('gallery',g[None,:,:])]:
        if arm in [key,'both']:
            v=np.broadcast_to(v,(*z.shape[:2],3))
            parts.extend([v,(v[:,:,:,None]*np.tanh(z)[:,:,None,:]).reshape(*z.shape[:2],45)])
    x=np.dstack(parts+[np.ones(z.shape[:2])])
    assert x.shape[2]==dict(base=16,query=64,gallery=64,both=112)[arm]
    return x


def main():
    train,cal,test=prepare()
    rows=[]
    logs=[]
    for arm in ['base','query','gallery','both']:
        w,log=panel_fit(design(train,arm),'smooth',np.arange(6))
        logs.append(dict(arm=arm,size=w.nbytes,**log))
        def predict(d):
            return design(d,arm)@w
        blocks=[scores(predict(d),0) for d in cal]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in blocks),np.inf)
        t=np.nextafter(np.sort(p)[-824],np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for (group,cat),d in test.items():
            z=predict(d)
            block=scores(z,0)
            for n,row in zip([1,len(block[0])],evaluate(z,t,h)):
                result=dict(group=group,category=cat,arm=arm,t=t,h=h,**row,**limit(block,n,row))
                if arm=='base':
                    ref,=[r for r in table('gate-limit') if r['category']==cat and r['scope']==row['scope']]
                    assert all(str(result[k])==ref[k] for k in ref)
                    base,=[r for r in table('fixed-transfer') if r['category']==cat and
                           r['scope']==row['scope'] and r['arm']=='smooth' and r['group']==group]
                    assert float(base['t'])==t and float(base['h'])==h
                rows.append(result)
    assert len(rows)==80
    save(ROOT/'cue-mix.csv',rows)
    save(ROOT/'cue-mix-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
