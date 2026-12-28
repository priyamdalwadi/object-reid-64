"""Compare shared support cohorts without persistent per-template adjustments."""
from candidate import (np,ROOT,BASE,csv,save,masked,gates,gallery,trials,outcomes,
                       winners,ties,audit,adjust,perf_counter,threadpool_limits,
                       load_inputs,candidate_scores)


def offsets(label,pack,values,bank,model,scale,stage,panel,costs):
    support,patch=bank
    _,q,p,v,ok,_=support
    size=sum(a.nbytes for a in [q['low'],q['sig'],p,v,ok,patch])
    start=perf_counter()
    scores,valid=candidate_scores(pack,values,support,patch,model,scale,True)
    order=np.argsort(-scores,axis=0,kind='stable')
    ranked=np.take_along_axis(scores,order,axis=0)
    elapsed=perf_counter()-start
    result={}
    good=pack[-1].any(1)
    for k in ([1,4,16] if label=='all' else [1,4]):
        active=valid.sum(0)>=k
        delta=ranked[:k][::-1].mean(0)
        delta[~active]=0
        result[label+str(k)]=delta
        ids=np.sort(order[:k,active]//2,axis=0)
        repeat=(np.diff(ids,axis=0)==0).any(0)
        costs.append(dict(panel=panel,stage=stage,source=label,k=k,shared_bytes=size,probes=len(ok),
                          usable=ok.sum(),valid=good.sum(),fallback=(good&~active).sum(),
                          repeated=repeat.sum(),mean_offset=.25*delta[active].mean(),score_sort_seconds=elapsed))
    return result


def run():
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'candidate.csv').open())
           if float(r['weight']) in [0,.25]}
    controls=dict(none='none',setup1='maximum',setup4='top4')
    rows=[]
    costs=[]
    for i,model,scale,ca,ev,flags,packs,cohorts in load_inputs(True):
        raw=[masked(model,d) for d in [ca,ev]]
        changes=[]
        for stage,(pack,values) in zip(['cal','test'],packs):
            result={'none':np.zeros(len(pack[-1]))}
            for label,bank in cohorts.items():
                result.update(offsets(label,pack,values,bank,model,scale,stage,i,costs))
            changes.append(result)
        for mode in changes[0]:
            c,e=[adjust(s,.25*a[mode]) for s,a in zip(raw,changes)]
            t,h=gates([gallery(c,0)[:2]],.5)
            block=trials(e,140)
            hit,unknown,_=outcomes(block,t,h)
            top=winners(block)
            if mode=='none':
                ref=hit,unknown,top
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                d.update(swaps=(top!=ref[2])[:n].sum(),gained=(hit&~ref[0])[:n].sum(),
                         lost=(ref[0]&~hit)[:n].sum(),added=(unknown&~ref[1])[:n].sum(),
                         removed=(~unknown&ref[1])[:n].sum())
                if mode in controls:
                    assert all(d[k]==int(prior[controls[mode],scope,str(i)][k]) for k in d)
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        print('done',i,flush=True)
    for mode in changes[0]:
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'])
    save(ROOT/'candidate-size.csv',rows)
    save(ROOT/'candidate-size-cost.csv',costs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
