"""Early feature fusion on the 420 original development objects."""
from group_cal import (np,BASE,ROOT,csv,run,combine,calibrate,audit,outcomes,save,
                       threadpool_limits,fit_arm,mix)
from record64 import normalize
from twin_codec import encode
from turn_input import development_ids


def inputs(mode,r,logs):
    if not mode:
        return None
    layer=np.load(ROOT/'layers.npz')
    native=np.load(ROOT/'native-image.npz')
    warp=np.load(ROOT/'warp.npz')
    assert set(layer['ids'].ravel())==set(development_ids())
    assert all(np.array_equal(d['ids'],layer['ids']) for d in (native,warp))
    output={}
    for label in ('native','thin','wide'):
        raw=native['low'] if label=='native' else warp[label+'_low']
        local=layer[label+mode]
        assert raw.shape==local.shape==(1680,768)
        x,y=normalize(raw),normalize(local)
        cosine=(x*y).sum(1)
        z=x+r*y
        norm=np.linalg.norm(z,axis=1)
        fallback=(raw==local).all(1)|(norm<1e-8)
        value=normalize(z)
        value[fallback]=raw[fallback]
        assert np.allclose(np.linalg.norm(value,axis=1),1,atol=1e-5)
        logs.append(dict(mode=mode,r=r,aspect=label,cosine=cosine.mean(),min_cosine=cosine.min(),
                         min_norm=norm.min(),fallback=fallback.sum(),total=len(raw)))
        output[label]=value
    return output


def main():
    prior={(int(r['panel']),r['scope']):r for r in csv.DictReader(
        (BASE/'score-mix.csv').open()) if r['family']=='asinh' and r['w']=='0.25'}
    rows,logs,controls,baseline=[],[],{},{}
    def inspect(i,packs):
        for j,(pack,values) in enumerate(packs):
            records=pack[-1]
            assert records.nbytes==140*64
            colors=encode(values[::2].reshape(-1,2,32),'enum')[0]
            other=np.hstack([records[:,16:44],records[:,57:60],colors])
            if not mode:
                controls[i,j]=other
            assert np.array_equal(other,controls[i,j])

    def observe(i,fit,bank,large,widths):
        heads=[]
        for rule,a in [('native',1),(np.max,2)]:
            head,kwargs=fit_arm([combine(d,rule) for d in fit],None,None,('asinh',a),{})
            heads.append((head,rule,kwargs))
        block,t,h=calibrate(mix(heads,bank))
        hit,err,_=outcomes(block,t,h)
        if not mode:
            baseline[i]=hit,err
        ref,base=baseline[i]
        for scope,n in [('first',1),('all',140)]:
            d=audit(block[:n],'sum',t,h)
            if not mode:
                row=prior[i,scope]
                assert (t,h)==(float(row['t']),float(row['h']))
                assert all(int(row[k])==v for k,v in d.items())
            d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                     added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum(),
                     large_hits=(large&hit)[:n].sum())
            rows.append(dict(panel=i,mode=mode or 'cls',r=r,scope=scope,t=t,h=h,**d))
        print(mode,r,i,d['correct'],d['unknown'],flush=True)

    for mode,r in [('',0)]+[(m,a) for m in ('6mean','12mean','12sd') for a in (.5,1)]:
        run(observe,dino=inputs(mode,r,logs),inspect=inspect)
    assert len(rows)==42
    save(ROOT/'early-mix.csv',rows)
    save(ROOT/'early-mix-input.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
