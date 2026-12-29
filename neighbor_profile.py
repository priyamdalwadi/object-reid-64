"""Profile agreement on the 21 other enrolled fingerprints."""
from collections import defaultdict
from neighbor_cache import (CATS,read,np,ROOT,threadpool_limits,path,inputs,sha256)
from excluded_cache import table
from excluded_odds import audit,save
import excluded_fusion as fusion


def agreement(a,b,valid):
    count=valid.sum(-1,keepdims=True)
    def describe(x):
        centered=np.where(valid,x-np.where(valid,x,0).sum(-1,keepdims=True)/np.maximum(count,1),0)
        norm=np.linalg.norm(centered,axis=-1,keepdims=True)
        unit=centered/np.where(norm<1e-10,np.inf,norm)
        top=np.argsort(np.where(valid,-x,np.inf),axis=-1,kind='stable')[...,:3]
        return unit,top
    x,i=describe(a)
    y,j=describe(b)
    overlap=(i[...,None]==j[...,None,:]).sum((-1,-2))/3
    return np.where(count>=3,np.stack([(x*y).sum(-1),overlap],axis=-1),0)


def profile(v,buf,q):
    s,_,_,_,probe=v
    n=len(s)
    assert buf.shape==(n,64) and q.shape==(2*n,337)
    ids=(np.arange(n)[:,None]+np.arange(22))%n
    win=(np.arange(n)[:,None]+s.argmax(2))%n
    gallery=np.broadcast_to(ids[:,None],s.shape)
    rivals=gallery[gallery!=win[:,:,None]].reshape(n,2*n,21)
    assert (rivals!=win[:,:,None]).all()
    idx=2*probe+np.arange(2*n)%2
    a=idx[:,:,None]
    b=win[:,:,None]
    ok=np.ones_like(rivals,bool)
    result=[]
    for start,end in [(0,23),(32,48)]:
        bits=2*np.unpackbits(buf[:,start:end],axis=1).astype(float)-1
        bits/=np.sqrt(bits.shape[1])
        x=q[:,:184] if start==0 else q[:,192:320]
        norm=np.linalg.norm(x,axis=1,keepdims=True)
        assert norm.min()>0
        result.append(agreement(((x/norm)@bits.T)[a,rivals],(bits@bits.T)[b,rivals],ok))
    g=buf[:,48:].astype(float).reshape(n,4,4)
    side=q[:,320:336].reshape(2*n,4,4)
    mask=(side[a,:,0]>0)&(g[b,:,0]>0)&(g[rivals,:,0]>0)
    def color(x,index):
        d=-np.log1p(abs(x[:,None]-g[None])).mean(-1)
        return (d[index,rivals]*mask).sum(-1)/np.maximum(mask.sum(-1),1)
    result.append(agreement(color(side,a),color(g,b),mask.any(-1)))
    aspect=buf[:,23]/42.5-3
    def shape(x):
        return -np.log1p(abs(x-aspect[rivals]))
    result.append(agreement(shape(q[a,-1]),shape(aspect[b]),ok))
    values=np.dstack(result)
    assert values.shape==(*win.shape,8) and np.max(abs(values))<1.000001
    return values


def run(extractor=profile,prefix='neighbor-profile'):
    out=defaultdict(list)
    fusion.rows,fusion.audit=[],[]
    prior=table('excluded-fusion')
    for cat in CATS:
        for fold in range(2):
            cb,tests=read(cat,fold)
            with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
                extra=[]
                for i,v in enumerate(cb+tests):
                    buf=z[f'buf{i}']
                    assert sha256(buf.tobytes()).hexdigest()==base[f'order{i}']
                    extra.append(extractor(v,buf,z[f'q{i}']))
            fusion.study(cat,fold,extra,out)
            for row in fusion.rows[-16:-8]:
                assert row['width']==8
                ref,=[r for r in prior if all(r[k]==str(row[k]) for k in
                      ['category','fold','start','scope','width'])]
                assert all(str(val)==ref[k] for k,val in row.items() if k not in
                           ('added','prevented','lost','gained'))
            print(cat,fold,'verified',flush=True)
    assert len(fusion.rows)==128
    save(ROOT/(prefix+'.csv'),fusion.rows)
    save(ROOT/(prefix+'-audit.csv'),fusion.audit)
    audit(out,prefix,(8,16))


if __name__=='__main__':
    with threadpool_limits(1):
        run()
