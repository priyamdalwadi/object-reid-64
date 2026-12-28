"""Direct and enumerated separate palettes."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate)
from twin_codec import encode,decode,score,normalize
from time import perf_counter


def check(i,v,kind,logs):
    n=v.shape[1]
    views=v[560*i:560*(i+1)]
    e=views[::2].reshape(-1,2,n)
    e=e[e.any(2).all(1)]
    code,d=encode(e,kind)
    start=perf_counter()
    found=decode(code,n,kind)
    elapsed=perf_counter()-start
    assert np.array_equal(found,d)
    flip,_=encode(e[:,::-1],kind)
    assert np.array_equal(flip,code.reshape(-1,2,8)[:,::-1].reshape(-1,16))
    reverse=decode(flip,n,kind)
    for rule in ['max','mean']:
        assert np.allclose(score(found,views[1::2],rule),score(reverse,views[1::2],rule))
    err=1-(np.sqrt(e)*normalize(found.astype(float))).sum(2)
    logs.append(dict(panel=i,bins=n,kind=kind,endpoints=err.size,empty=(~found.any(2)).sum(),
                     mean_squared_hellinger=err.mean(),decode_us_per_record=elapsed*1e6/len(e)))


def run():
    rows=[]
    logs=[]
    reference={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'polarity.csv').open())
           if r['mode']=='max'}
    recurring=np.zeros((3,140,140),bool)
    for r in csv.DictReader((BASE/'recurring-details.csv').open()):
        recurring[int(r['panel']),int(r['source']),int(r['target'])]=True
    assert recurring.sum()==28
    old=np.load(ROOT/'physical.npz')
    banks=dict(generate(old,[],{'setup16','setup24','setup32'}))
    arms=[('proxy',24,'max')]+[(k,n,r) for k,n in [('direct',16),('direct',32),('enum',24),('enum',32)] for r in ['max','mean']]
    for kind,n,rule in arms:
        tables=banks['setup'+str(n)]
        mode=kind+str(n)+'-'+rule
        metric='views-max' if kind=='proxy' else 'twins-'+kind+'-'+rule
        detail=np.zeros((1680,4))
        if kind!='proxy' and rule=='max':
            for i in range(3):
                check(i,tables[i],kind,logs)
        source=load_inputs(True,True,palettes=tables,palette_metric=metric,local_detail=detail)
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
            scores=[]
            for data,(pack,values) in zip([ca,ev],packs):
                q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
                off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
                s=adjust(masked(model,data),.25*off['maximum'])
                scores.append(np.where(data[1],s-.25*q[:,None],s))
            c,e=scores
            cal=[gallery(c,0)[:2]]
            t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
            h=gates(cal,.5)[1]
            block=trials(e,140)
            hit,err,extra=outcomes(block,t,h)
            if kind=='proxy':
                reference[i]=hit,err
            old_hit,old_err=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if kind=='proxy':
                    assert all(d[k]==int(prior['max',scope,str(i)][k]) for k in d)
                shift,idx=np.nonzero(err[:n])
                a=(shift+22+idx//2)%140
                b=(shift+extra[1][shift,44+idx,-1])%140
                d['recurring']=recurring[i,a,b].sum()
                d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                d.update(gain=(hit&~old_hit)[:n].sum(),loss=(~hit&old_hit)[:n].sum(),
                         added=(err&~old_err)[:n].sum(),removed=(~err&old_err)[:n].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'],flush=True)
    save(ROOT/'twins.csv',rows)
    save(ROOT/'twins-coverage.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
