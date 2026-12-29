"""Audit training membership in the fixed query reference bank."""
from time import perf_counter
from mixed_codec import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                         audit,threadpool_limits,load_inputs,candidate_scores,
                         measurements,outcomes,generate,branch)
from breadth import extract
from candidate import frames,split,subset,MASK
from nuisance import transform
from two_way import verify


def raw_offsets(pack,values,model,scale,banks,side,means):
    start=perf_counter()
    matrices=[]
    for support,hist,mapping in banks:
        probe=pack
        if mapping is not None:
            q={k:(side[k]-means[k])@a+means[k] for k,a in mapping.items()}
            probe=(None,q,*pack[2:5],None)
        s,ok=candidate_scores(support,hist,probe,values[1::2],model,scale,True)
        assert np.array_equal(s>MASK,ok)
        matrices.append(s)
    scores=np.hstack(matrices)
    assert scores.shape==(280,128)
    use=(scores>MASK).sum(1)>=4
    offsets=np.zeros(len(use))
    offsets[use]=np.sort(scores[use],axis=1)[:,-4:].mean(1)
    return offsets,scores,use,perf_counter()-start


def run(observer=None):
    rows=[]
    logs=[]
    memo={'level_logs':[]}
    bases={}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,None,{'setup32'}))['setup32']
    bounds,details,_=extract(old)
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'nested-levels.csv').open())}
    for mode in ['PP16-native','GP16-native','PP16-nested-relative']:
        if observer and mode.startswith('GP'):
            continue
        nested='nested' in mode
        banks=[]
        ids=[]
        def collect(panel,held,ref,raw,mapping,pack,local):
            if not banks:
                test,learn,cal,refs=split(old,panel)
                assert len(np.unique(np.r_[test,learn,cal,refs]))==420
                for group in (cal,test):
                    views,_=transform(ref,subset(raw,frames(group)),4,.5)
                    queries.append({k:views[k][1::2] for k in mapping})
                means.update({k:ref[k][1::2].mean(0) for k in mapping})
            ids.extend(held)
            assert len(held)==32 and pack[-1].shape==(32,64)
            banks.append((pack,local,mapping))
        queries=[]
        means={}
        source=load_inputs(True,True,branch(mode[:4],bases),palettes=tables,
                           palette_metric='twins-enum-mean',row_bounds=(bounds,True),
                           breadth='nested' if nested else False,fold_hook=collect,
                           local_detail=details['relative' if nested else 'native'],
                           dual=('original',0,None,memo))
        for i,model,scale,ca,ev,flags,packs,cohorts,values in source:
            assert np.array_equal(ids,split(old,i)[1]) and len(banks)==4
            if observer:
                observer(mode,i,model,scale,ca,ev,packs,cohorts,banks,queries,means)
            else:
                extra=0
                for bank,hist,mapping in banks:
                    m=bank[0]
                    extra+=sum(a.nbytes for a in mapping.values())
                    extra+=sum(b.nbytes for b,w in m['pyramid'].values() if b is not None)
                    if nested:
                        extra+=m['levels'].nbytes
                results={w:[] for w in [0.,.5,1.]}
                for stage,data,(pack,hist),side in zip(['cal','eval'],[ca,ev],packs,queries):
                    off,_=candidate_scores(pack,hist,*cohorts['setup'],model,scale)
                    s=adjust(masked(model,data),.25*off['maximum'])
                    offsets=[]
                    for label,parts in [('final',[(cohorts['all'][0],values,None)]),('cross',banks)]:
                        q,z,use,elapsed=raw_offsets(pack,hist,model,scale,parts,side,means)
                        if offsets:
                            assert np.array_equal(z>MASK,mask)
                        mask=z>MASK
                        offsets.append(q)
                        # Stable ties for diagnostic membership only.
                        winners=np.argsort(-z[use],axis=1,kind='stable')[:,:4]//32
                        for j,v in enumerate(np.split(z,4,axis=1)):
                            valid=v[v>MASK]
                            logs.append(dict(mode=mode,panel=i,stage=stage,bank=label,group=j,
                                             pairs=len(valid),mean=valid.mean(),sd=valid.std(),
                                             p99=np.percentile(valid,99),top4_share=(winners==j).mean(),
                                             fallback=(pack[4]&~use).sum(),offset=q[use].mean(),
                                             extra_bytes=extra if label=='cross' else 0,seconds=elapsed))
                    a,b=offsets
                    for w,pair in results.items():
                        adjusted=np.where(data[1],s-.25*((1-w)*a+w*b)[:,None],s)
                        verify(s,adjusted)
                        pair.append(adjusted)
                for w,(c,e) in results.items():
                    cal=[gallery(c,0)[:2]]
                    t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
                    h=gates(cal,.5)[1]
                    block=trials(e,140)
                    hit,err,detail=outcomes(block,t,h)
                    if w==0:
                        ref,base,previous=hit,err,detail
                    assert np.array_equal(previous[1],detail[1])
                    assert np.array_equal(previous[2]==previous[3],detail[2]==detail[3])
                    for scope,n in [('first',1),('all',140)]:
                        d=audit(block[:n],'sum',t,h)
                        if w==0:
                            assert all(d[k]==int(prior[mode,scope,str(i)][k]) for k in d)
                        d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                                 added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
                        rows.append(dict(mode=mode,weight=w,scope=scope,panel=i,t=t,h=h,**d))
            banks.clear()
            ids.clear()
            queries.clear()
            means.clear()
            print(mode,i,flush=True)
    if observer:
        return
    assert len(rows)==54 and len(logs)==144
    save(ROOT/'bank-shift.csv',rows)
    save(ROOT/'bank-shift-cost.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
