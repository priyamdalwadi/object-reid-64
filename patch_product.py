"""Compare linear and product patch pooling with matched 96-bit blocks."""
from words import (np,ROOT,BASE,save,csv,development_ids,threadpool_limits,
                   build,compare_panel,frames,subset,train,masked,gates,
                   gallery,trials,audit,normalize)
from physical_transfer import MASK


def moments(data):
    rng=np.random.default_rng(2026)
    a,b=rng.standard_normal((2,768,96)).astype('f')
    x=data['tokens']
    count=data['count']
    first=x@a
    start=np.cumsum(count)-count
    ok=count>0
    output={}
    for name,v in [('mean',first),('product',first*(x@b))]:
        mu=np.zeros((len(count),96),'f')
        mu[ok]=np.add.reduceat(v,start[ok],axis=0)/count[ok,None]
        output[name]=mu
    return output


def centered(values,ref,count):
    out=np.zeros_like(values)
    for role in [0,1]:
        sel=ref[role::2]
        mu=values[sel[count[sel]>0]].mean(0)
        out[role::2]=normalize(values[role::2]-mu)
    out[count==0]=0
    return out


def encode(pack,v):
    e=v[::2].reshape(-1,2,96).mean(1)
    good=pack[-1].any(1)
    assert np.linalg.norm(e[good],axis=1).min()>1e-8
    codes=np.packbits(e>=0,axis=1)
    (x,valid),r=compare_panel(pack,{},-1,False,codes)
    bits=np.unpackbits(r,axis=1)
    assert np.array_equal(bits[good],e[good]>=0)
    similarity=v[1::2].astype(float)@(2.*bits-1).T/np.sqrt(96)
    return (np.dstack([x,similarity]),valid),bits[good]


def ties(block):
    total=0
    for a,b,_,_ in block:
        scores=np.vstack([a,b])
        lo,hi=np.sort(scores,1)[:,-2:].T
        total+=int(sum((hi>MASK)&(hi==lo)))
    return total


def main():
    cache=dict(np.load(ROOT/'native-image.npz'))
    old=np.load(ROOT/'physical.npz')
    ids=cache['ids']
    assert set(ids.ravel())==set(development_ids()) and np.array_equal(old['ids'],ids)
    source=dict(low=cache['low'],sig=cache['sig'],lab=cache['p'][:,:,:4].reshape(-1,16))
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'angle-fit.csv').open())
           if r['mode']=='full'}
    rows=[]
    costs=[]
    for layer in [0,6,9,12]:
        if layer:
            data=dict(np.load(ROOT/f'words-{layer}.npz'))
            assert np.array_equal(ids,data['ids'])
            pooled_views=moments(data)
        for i in range(3):
            test,learn,cal=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
            refs=learn[old['valid'].reshape(-1,4)[learn].all(1)][:12]
            learn=np.setdiff1d(learn,refs)
            ref=subset(source,frames(refs))
            sets=[frames(g) for g in [learn,cal,test]]
            bank=[build(ref,source,g,cache) for g in sets]
            for k in (pooled_views if layer else [0]):
                mode=f'b{layer}_{k}' if layer else 'full'
                if layer:
                    values=centered(pooled_views[k],frames(refs),data['count'])
                    parts=[encode(pack,values[g]) for pack,g in zip(bank,sets)]
                    tr,ca,ev=[p[0] for p in parts]
                    r=parts[-1][1]
                    costs.append(dict(mode=mode,panel=i,projection_bytes=768*96*4*(1 if k=='mean' else 2),
                                      center_bytes=2*96*4,usable=len(r),ones=r.sum(),bits=r.size,
                                      duplicates=len(r)-len(np.unique(r,axis=0)),
                                      constant_bits=(np.ptp(r,axis=0)==0).sum()))
                else:
                    tr,ca,ev=[compare_panel(pack,{},-1,False) for pack in bank]
                model=train([tr])
                t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
                block=trials(masked(model,ev),140)
                if layer:
                    costs[-1]['ties']=ties(block)
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    if mode=='full':
                        assert all(d[key]==int(prior[scope,str(i)][key]) for key in d)
                    assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                    rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        print('done',layer,flush=True)
    for mode in dict.fromkeys(r['mode'] for r in rows):
        for scope in ['first','all']:
            group=[r for r in rows if r['scope']==scope and r['mode']==mode]
            assert len(group)==3
            pooled={key:sum(r[key] for r in group) for key in d}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**pooled))
            print(mode,scope,pooled['correct'],pooled['rank'],pooled['unknown'],pooled['false_pairs'])
    save(ROOT/'patch-product.csv',rows)
    save(ROOT/'patch-product-cost.csv',costs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
