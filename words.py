"""Physical foreground bag-of-words comparisons at 64 bytes."""
from time import perf_counter
from vertical import (np,ROOT,BASE,save,csv,development_ids,threadpool_limits,
                      build,compare_panel,frames,subset,train,masked,gates,
                      gallery,trials,audit)
from record64 import normalize


def vocabulary(data,indices,valid,k):
    count=data['count']
    end=np.cumsum(count)
    rng=np.random.default_rng(2026)
    sel=np.concatenate([end[i]-count[i]+rng.choice(count[i],32,replace=count[i]<32)
                        for i in indices if count[i] and valid[i]])
    tokens=data['tokens']
    x=tokens[sel]
    centers=x[rng.choice(len(x),k,replace=False)].copy()
    for _ in range(20):
        labels=(x@centers.T).argmax(1)
        membership=np.eye(k,dtype='f')[labels]
        sums=membership.T@x
        active=membership.any(0)
        centers[active]=normalize(sums[active])
    labels=(tokens@centers.T).argmax(1)
    hist=np.zeros((len(count),k))
    np.add.at(hist,(np.repeat(np.arange(len(count)),count),labels),1)
    assert np.array_equal(hist.sum(1),count)
    return hist/count[:,None].clip(1),centers.nbytes


def encode(pack,hist,probe=None):
    e=hist[::2].reshape(-1,2,hist.shape[1])
    metric=pack[0].get('palette_metric','bc')
    if metric.startswith('twins-'):
        from twin_codec import pair
        return pair(pack,e,hist[1::2] if probe is None else probe,*metric.split('-')[1:])
    avg=e.sum(1)/e.any(2).sum(1)[:,None].clip(1)
    bins=hist.shape[1]
    assert bins in (16,24,32,48,96)
    bits=96//bins
    digits=((avg>0) if bins==96 else np.rint(((1<<bits)-1)*np.sqrt(avg))).astype('u1')
    shifts=np.arange(bits,dtype='u1')[::-1]
    planes=(digits[:,:,None]>>shifts)&1
    codes=np.packbits(planes.reshape(len(avg),96),axis=1)
    assert codes.shape==(len(avg),12)
    views=metric.startswith('views-')
    if views:
        import palette_views
        assert bins==24
        base=pack[-1].copy()
        active=base.any(1)
        base[active,60:64]=palette_views.code(e[active])
        pack=(*pack[:-1],base)
    (x,valid),r=compare_panel(pack,{},-1,False,codes)
    if views:
        r,field=r
        assert np.array_equal(field,base[:,60:64])
        x[:,:,4]=0
        mode=metric.split('-')[1]
        metric='log'
    unpacked=np.unpackbits(r,axis=1).reshape(len(r),bins,bits)
    decoded=(unpacked<<shifts).sum(2,dtype='u1')
    good=pack[-1].any(1)
    assert np.array_equal(decoded[good],digits[good])
    unit=normalize(decoded.astype(float))
    assert np.allclose(np.linalg.norm(unit,axis=1),decoded.any(1))
    query=hist[1::2] if probe is None else probe
    similarity=np.sqrt(query)@unit.T
    if metric in ('hellinger','log'):
        gap=1-similarity.clip(0,1)
        similarity=1-(np.sqrt(gap) if metric=='hellinger' else np.log1p(20*gap)/np.log(21))
        similarity[~query.any(1)]=0
        similarity[:,~decoded.any(1)]=0
    elif metric in ('intersection','chi'):
        p=unit[None,:,:]**2
        q=query[:,None,:]
        if metric=='intersection':
            similarity=np.minimum(p,q).sum(2)
        else:
            denom=p+q
            similarity=np.divide(2*p*q,denom,out=np.zeros_like(denom),where=denom>0).sum(2)
    else:
        assert metric=='bc'
    if views:
        similarity=palette_views.score(unit,field,query,similarity,mode)
    assert np.isfinite(similarity).all()
    return (np.dstack([x,similarity]),valid),decoded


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
        for i in range(3):
            test,learn,cal=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
            refs=learn[old['valid'].reshape(-1,4)[learn].all(1)][:12]
            learn=np.setdiff1d(learn,refs)
            ref=subset(source,frames(refs))
            sets=[frames(g) for g in [learn,cal,test]]
            bank=[build(ref,source,g,cache) for g in sets]
            for k in ([24,96] if layer else [0]):
                mode=f'b{layer}k{k}' if layer else 'full'
                if layer:
                    start=perf_counter()
                    values,size=vocabulary(data,sets[0],cache['valid'],k)
                    elapsed=perf_counter()-start
                    parts=[encode(pack,values[g]) for pack,g in zip(bank,sets)]
                    tr,ca,ev=[p[0] for p in parts]
                    r=parts[-1][1]
                    costs.append(dict(mode=mode,panel=i,codebook_bytes=size,fit_assign_seconds=elapsed,
                                      records=len(r),empty=(~r.any(1)).sum(),occupied=(r>0).sum(),
                                      max_code=(r==(15 if k==24 else 1)).sum(),bins=r.size,
                                      full=r.all(1).sum(),unsupported=(data['count'][sets[-1]]==0).sum()))
                else:
                    tr,ca,ev=[compare_panel(pack,{},-1,False) for pack in bank]
                model=train([tr])
                t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
                block=trials(masked(model,ev),140)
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
    save(ROOT/'words.csv',rows)
    save(ROOT/'words-cost.csv',costs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
