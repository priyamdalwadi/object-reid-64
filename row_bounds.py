"""Vertical mask bounds at fixed record size."""
from pyramid import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate,selector_for)
from palette import load
from turn_input import development_ids


def measure(old,logs):
    ids=old['ids'].ravel()
    assert set(ids)==set(development_ids())
    _,masks=load(ids)
    rows=[np.nonzero(m)[0] for m in masks.reshape(-1,144,192)]
    native=np.load(ROOT/'native-image.npz')
    assert np.array_equal(old['ids'],native['ids'])
    valid=native['valid']
    result={}
    for p in (1,0,.25,2,5):
        def bounds(y):
            if not len(y):
                return np.zeros(2)
            return (np.percentile(y,[p,100-p],method='linear')+.5)/144
        v=result[p]=np.stack([bounds(y) for y in rows])
        if p==1:
            assert np.array_equal(v,native['v'][:,:2])
        assert np.all(v[:,1]>=v[:,0]) and np.all((v>=0)&(v<=1))
        noisy=np.stack([bounds(np.r_[y,0]) for y in rows])
        shift=144*abs(noisy[valid,0]-v[valid,0])
        diff=144*abs(v[valid]-result[1][valid])
        logs.append(dict(percentile=p,views=len(v),usable=valid.sum(),
                         empty=sum(not len(y) for y in rows),
                         collapsed=(v[valid,0]==v[valid,1]).sum(),
                         mean_abs_change=diff.mean(),p95_abs_change=np.percentile(diff,95),
                         mean_top_noise=shift.mean(),p95_top_noise=np.percentile(shift,95),
                         max_top_noise=shift.max()))
    return result


def run():
    rows=[]
    logs=[]
    memo={}
    bases={}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,None,{'setup32'}))['setup32']
    banks=measure(old,logs)
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'pyramid.csv').open())}
    for neural,selector in [('2026-gaussian',None),('eig-16',selector_for('eig',16,[],bases))]:
        reference={}
        for p,extra in [(p,e) for p in banks for e in (False,True)]:
            mode=f'{neural}-p{p}-extra{int(extra)}'
            control=p==1 and not extra
            metric='twins-enum-mean'
            source=load_inputs(True,True,selector,palettes=tables,
                               palette_metric=metric,local_detail=np.zeros((1680,4)),
                               dual=('original',0,None,memo),row_bounds=(banks[p],extra))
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
                hit,err,detail=outcomes(block,t,h)
                win=np.where(detail[2]>detail[3],detail[1][:,:,-1],-1)
                if control:
                    reference[i]=hit,err,win
                old_hit,old_err,old_win=reference[i]
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    if control:
                        assert all(d[k]==int(prior[neural,scope,str(i)][k]) for k in d)
                    d.update(known_flips=(win[:n,:44]!=old_win[:n,:44]).sum(),
                             unknown_flips=(win[:n,44:]!=old_win[:n,44:]).sum())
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
    save(ROOT/'row-bounds.csv',rows)
    save(ROOT/'row-bounds-quality.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
