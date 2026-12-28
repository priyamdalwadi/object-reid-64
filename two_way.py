"""Subtract query and enrollment offsets derived independently from raw scores."""
from candidate import (np,ROOT,BASE,csv,save,masked,gates,gallery,trials,outcomes,MASK,
                       winners,ties,audit,adjust,perf_counter,threadpool_limits,
                       load_inputs,candidate_scores)


def query_offsets(pack,values,cohort,fit_values,model,scale,stage,i,costs):
    start=perf_counter()
    s,valid=candidate_scores(cohort,fit_values,pack,values[1::2],model,scale,True)
    assert s.shape==(280,128)
    eligible=valid.sum(1)>=4
    q=np.zeros(len(s))
    q[eligible]=np.sort(s[eligible],axis=1)[:,-4:].mean(1)
    elapsed=perf_counter()-start
    costs.append(dict(panel=i,stage=stage,records=128,usable=valid.any(0).sum(),
                      fallback=(pack[4]&~eligible).sum(),valid_queries=eligible.sum(),
                      mean=q[eligible].mean(),sd=q[eligible].std(),seconds=elapsed))
    return q


def verify(left,right):
    assert np.array_equal(left==MASK,right==MASK)
    assert np.array_equal(left.argsort(1),right.argsort(1))
    use=(left>MASK).sum(1)>=2
    def gap(s):
        return np.diff(np.sort(s[use],axis=1)[:,-2:],axis=1)
    a,b=gap(left),gap(right)
    assert np.array_equal(a==0,b==0) and np.allclose(a,b,rtol=0,atol=1e-12)


def run(observer=None):
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'candidate-size.csv').open())}
    rows=[]
    costs=[]
    modes=['none','setup1','all4']
    weights=[0.,.25,.5]
    for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in load_inputs(True,True):
        raw=[masked(model,d) for d in [ca,ev]]
        shifts=[]
        for stage,(pack,values) in zip(['cal','test'],packs):
            query=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,stage,i,costs)
            changes={'none':np.zeros(len(pack[-1]))}
            for label,k in [('setup',1),('all',4)]:
                s,valid=candidate_scores(pack,values,*cohorts[label],model,scale,True)
                offset=np.sort(s,axis=0)[-k:].mean(0)
                changes[label+str(k)]=np.where(valid.sum(0)>=k,offset,0.)
            shifts.append((query,changes))
        for mode in modes:
            unshifted=[adjust(s,.25*a[mode]) for s,(_,a) in zip(raw,shifts)]
            for weight in weights:
                c,e=[np.where(s>MASK,s-weight*q[:,None],MASK) for s,(q,_) in zip(unshifted,shifts)]
                verify(unshifted[0],c)
                verify(unshifted[1],e)
                t,h=gates([gallery(c,0)[:2]],.5)
                block=trials(e,140)
                if observer is not None and mode=='setup1' and weight==.25:
                    observer(i,gallery(c,0),block)
                hit,unknown,_=outcomes(block,t,h)
                top=winners(block)
                if weight==0:
                    ref=hit,unknown,top
                assert np.array_equal(top,ref[2])
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                    if weight==0:
                        assert all(d[k]==int(prior[mode,scope,str(i)][k]) for k in d)
                    assert d['rank']==int(prior[mode,scope,str(i)]['rank'])
                    d.update(gained=(hit&~ref[0])[:n].sum(),lost=(ref[0]&~hit)[:n].sum(),
                             added=(unknown&~ref[1])[:n].sum(),removed=(~unknown&ref[1])[:n].sum())
                    rows.append(dict(mode=mode,weight=weight,scope=scope,panel=i,t=t,h=h,**d))
        print('done',i,flush=True)
    if observer is not None:
        return
    for mode in modes:
        for weight in weights:
            for scope in ['first','all']:
                group=[r for r in rows if (r['mode'],r['weight'],r['scope'])==(mode,weight,scope)]
                assert len(group)==3
                d={key:sum(r[key] for r in group) for key in list(rows[0])[6:]}
                rows.append(dict(mode=mode,weight=weight,scope=scope,panel='pooled',t='',h='',**d))
                print(mode,weight,scope,d['correct'],d['unknown'],d['false_pairs'])
    save(ROOT/'two-way.csv',rows)
    save(ROOT/'two-way-cost.csv',costs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
