"""Fixed-byte palette similarity study."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate)


def run():
    rows=[]
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'binning.csv').open())}
    reference={}
    original={}
    tables=dict(generate(np.load(ROOT/'physical.npz'),[],{'setup24','expanded48'}))
    assert len(tables)==2
    arms=[(name,metric) for metric in ['bc','hellinger','log','intersection','chi'] for name in tables]
    for name,metric in arms:
        mode=name+'-'+metric
        source=load_inputs(True,True,palettes=tables[name],palette_metric=metric)
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
            for j,(pack,v) in enumerate(packs):
                digits=np.rint(np.sqrt(v[::2].reshape(140,2,-1).mean(1))*((1<<(96//v.shape[1]))-1)).astype('u1')
                if metric=='bc':
                    original[name,i,j]=digits
                assert np.array_equal(original[name,i,j],digits)
                assert pack[0]['palette_metric']==cohorts['all'][0][0]['palette_metric']==metric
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
            hit,err,_=outcomes(block,t,h)
            if metric=='bc':
                reference[name,i]=hit,err
            old_hit,old_err=reference[name,i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if metric=='bc':
                    assert all(d[k]==int(prior[name,scope,str(i)][k]) for k in d)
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
    save(ROOT/'kernels.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
