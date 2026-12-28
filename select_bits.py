"""Select shared sign projections from other training IDs only."""
from itertools import combinations
from time import perf_counter
from candidate import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,frames,
                       ties,audit,threadpool_limits,load_inputs,candidate_scores,subset)
from nuisance import transform
from quarter_final import measurements
from record64 import normalize
from two_way import query_offsets
from failure import outcomes


def vectors(g,ref,raw,cache,mapping):
    valid=cache['valid'].reshape(-1,4)[g].all(1)
    a,_=transform(ref,subset(raw,frames(g[valid])),4,.5)
    result={}
    for key,mat in mapping.items():
        def role(j):
            mu=ref[key][j::2].mean(0)
            v=(a[key][j::2]-mu)@mat+mu
            return normalize(v-mu).reshape(valid.sum(),2,-1)
        center=ref[key][::2].mean(0)
        enrollment=normalize((role(0).mean(1)+center)-center)
        side=role(1)
        result[key]=np.stack([enrollment,side[:,0],side[:,1]])
    return result


def statistics(v,proj):
    bits=((v@proj)>=0).astype(float)
    z=2*bits-1
    n=z.shape[1]
    same=(z[0]*z[1:]).mean((0,1))
    other=(z[0].sum(0)*z[1:].sum(1).mean(0)/n-same)/(n-1)
    utility=(same-other)/2
    freq=bits.mean(1)
    ok=((freq>=.1)&(freq<=.9)).all(0)
    unit=normalize((bits-bits.mean(1,keepdims=True)).transpose(0,2,1))
    return utility,ok,unit,freq


def select(mode,utility,ok,unit,width):
    if mode=='prefix':
        return np.arange(width)
    assert ok.sum()>=width
    score=np.where(ok,utility,-np.inf)
    if mode=='agree':
        return np.argsort(-score,kind='stable')[:width]
    assert mode=='greedy'
    worst=np.zeros(len(ok))
    chosen=[]
    for _ in range(width):
        j=np.argmax(score-.5*worst)
        chosen.append(j)
        score[j]=-np.inf
        corr=abs(unit@unit[:,j,:,None]).max(0).ravel()
        worst=np.maximum(worst,corr)
    return np.array(chosen)


def factory(mode,logs):
    banks={k:np.random.default_rng(511+j).standard_normal((768,1024)).astype('f')
           for j,k in enumerate(['low','sig'])}
    folds={}
    def selector(i,held,other,ref,raw,cache,mapping,test):
        start=perf_counter()
        train=vectors(other,ref,raw,cache,mapping)
        result={}
        for key,width in [('low',160),('sig',96)]:
            p=banks[key]
            utility,ok,unit,freq=statistics(train[key],p)
            idx=select(mode,utility,ok,unit,width)
            assert len(np.unique(idx))==width
            result[key]=p[:,idx].copy()
            folds.setdefault((i,key),[]).append(set(idx))
        seconds=perf_counter()-start
        # Audit only after both selections are complete.
        group=test if held is None else held
        assert not np.intersect1d(group,other).size
        audit_vectors=vectors(group,ref,raw,cache,mapping)
        for key,p in result.items():
            sets=folds[i,key]
            overlap=np.mean([len(a&b)/p.shape[1] for a,b in combinations(sets[:4],2)]) if held is None else ''
            for stage,v in [('fit',train[key]),('test' if held is None else 'held',audit_vectors[key])]:
                u,ok,unit,freq=statistics(v,p)
                corr=abs(unit@unit.transpose(0,2,1))
                off=~np.eye(len(u),dtype=bool)
                logs.append(dict(mode=mode,panel=i,fold=len(sets)-1,branch=key,stage=stage,
                                 complete=v.shape[1],width=p.shape[1],utility=u.mean(),ones=freq.mean(),
                                 low_support=(~ok).sum(),corr=corr[:,off].mean(),overlap=overlap,
                                 shared_bytes=p.nbytes,selection_seconds=seconds))
        return result
    return selector


def run():
    rows=[]
    logs=[]
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'two-way-gates.csv').open())
           if r['limit']=='24' and r['beta']=='0.5'}
    modes=['original','prefix','agree','greedy']
    for mode in modes:
        select_map=None if mode=='original' else factory(mode,logs)
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in load_inputs(True,True,select_map):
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
            hit=outcomes(block,t,h)[0]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='original':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'],flush=True)
    save(ROOT/'select-bits.csv',rows)
    save(ROOT/'select-bits-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
