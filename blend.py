"""Paired late fusion on the same 64-byte gallery."""
from candidate import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                       ties,audit,threadpool_limits,load_inputs,candidate_scores,
                       train,samples,optimize,MASK,perf_counter)
from binning import generate,measurements,query_offsets,outcomes
from dual_score import split_scores
from twin_codec import encode

COLUMNS='dino sig height position unused brightness chroma laplacian gradient a b local palette'.split()


def drop(data):
    x,ok=data
    assert x.shape[-1]==len(COLUMNS)
    return np.delete(x,COLUMNS.index('local'),axis=2),ok


def shorter(fit):
    groups=[drop(d) for d in fit]
    base=train(groups)
    bank=samples(groups,base[2])
    x,w,q,g=bank[True]
    weight=1/np.bincount(q)[q]
    bank[True]=x,weight/weight.sum(),q,g
    model=optimize(bank,base,{False:.05,True:.30},{},by_id=True)
    return lambda data:masked(model,drop(data))


def run():
    rows=[]
    logs=[]
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'dual.csv').open())}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup32'}))['setup32']
    cache=np.load(ROOT/'layers.npz')
    assert np.array_equal(cache['ids'],old['ids'])
    local={k:cache[k+'12mean'] for k in ['native','thin','wide']}
    memo={}
    weights=[0.,1.,.25,.5,.75]
    for seed in range(2026,2030):
        def selector(*args):
            return seed,'full'
        source=load_inputs(True,True,selector,with_fit=True,palettes=tables,palette_metric='twins-enum-mean',
                           local_detail=np.zeros((1680,4)),dual=('12mean',32,local,memo))
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values,fit in source:
            short=shorter(fit)
            for data,(pack,values) in zip([ca,ev],packs):
                m,q,_,_,_,r=pack
                record=r.copy()
                colors=encode(values[::2].reshape(-1,2,32),'enum')[0]
                valid=r.any(1)
                record[valid,44:56]=colors[valid,:12]
                record[valid,60:64]=colors[valid,12:]
                assert record.nbytes==len(r)*64
                _,suffix=split_scores(m,q,record)
                assert np.array_equal(suffix,data[0][:,:,COLUMNS.index('local')])
                record[valid,16:20]^=255
                prefix,changed=split_scores(m,q,record)
                assert np.allclose(changed[:,valid],-suffix[:,valid])
                altered=data[0].copy()
                altered[:,:,11]=changed
                assert np.array_equal(short(data),short((altered,data[1])))
                assert np.allclose(prefix[:,valid],data[0][:,valid,0])
            scores=[]
            for label,head in [('short',short),('full',model)]:
                start=perf_counter()
                adjusted=[]
                for data,(pack,values) in zip([ca,ev],packs):
                    q=query_offsets(pack,values,cohorts['all'][0],fit_values,head,scale,'',i,[])
                    off,_=candidate_scores(pack,values,*cohorts['setup'],head,scale)
                    raw=short(data) if label=='short' else masked(head,data)
                    s=adjust(raw,.25*off['maximum'])
                    adjusted.append(np.where(data[1],s-.25*q[:,None],MASK))
                logs.append(dict(seed=seed,panel=i,head=label,seconds=perf_counter()-start,
                                 calibration_sd=adjusted[0][ca[1]].std()))
                scores.append(adjusted)
            for w in weights:
                fused=[]
                for a,b in zip(*scores):
                    ok=a>MASK
                    assert np.array_equal(ok,b>MASK)
                    s=np.full_like(a,MASK)
                    s[ok]=(1-w)*a[ok]+w*b[ok]
                    assert np.isfinite(s).all()
                    fused.append(s)
                c,e=fused
                cal=[gallery(c,0)[:2]]
                t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
                h=gates(cal,.5)[1]
                block=trials(e,140)
                hit,err,_=outcomes(block,t,h)
                if w==0:
                    ref=hit,err
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    if seed==2026 and w in (0,1):
                        control=prior['12mean32' if w else 'pad32',scope,str(i)]
                        assert all(d[k]==int(control[k]) for k in d)
                    d.update(gain=(hit&~ref[0])[:n].sum(),loss=(~hit&ref[0])[:n].sum(),
                             added=(err&~ref[1])[:n].sum(),removed=(~err&ref[1])[:n].sum())
                    rows.append(dict(seed=seed,weight=w,scope=scope,panel=i,t=t,h=h,**d))
        for w in sorted(weights):
            for scope in ['first','all']:
                group=[r for r in rows if (r['seed'],r['weight'],r['scope'])==(seed,w,scope)]
                assert len(group)==3
                d={key:sum(r[key] for r in group) for key in list(rows[0])[6:]}
                rows.append(dict(seed=seed,weight=w,scope=scope,panel='pooled',t='',h='',**d))
                if scope=='all':
                    print(seed,w,d['correct'],d['unknown'],d['false_pairs'],flush=True)
    save(ROOT/'blend.csv',rows)
    save(ROOT/'blend-cost.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
