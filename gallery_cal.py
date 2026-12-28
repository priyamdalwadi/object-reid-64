"""Compare fixed and gallery-conditioned thresholds on ALOI development."""
from candidate import (np,BASE,ROOT,csv,save,masked,trials,adjust,split,MASK,
                       audit,threadpool_limits,load_inputs,candidate_scores,perf_counter)
from quarter_final import measurements
from two_way import query_offsets
from calibration import floor_for,stats


def thresholds(p,u,limit):
    n=len(p)*limit//6116
    t=np.nextafter(np.sort(p)[-1-n],np.inf)
    conf=u[0]+.5*u[1]
    h=floor_for(conf,len(conf))
    assert (p>=t).sum()<=n and 100*(conf>=h).sum()<len(conf)
    return t,h


def adapt(z,limit):
    assert z.shape==(280,22)
    return thresholds(z.ravel(),stats(z,-1),limit)


def run():
    old=np.load(ROOT/'physical.npz')
    prior={(r['limit'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'two-way-gates.csv').open())
           if r['beta']=='0.5'}
    rows=[]
    costs=[]
    for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in load_inputs(True,True):
        ids=old['ids'].ravel()[np.concatenate(split(old,i))]
        assert len(np.unique(ids))==420
        (cp,cv),(ep,evv)=packs
        query=query_offsets(cp,cv,cohorts['all'][0],fit_values,model,scale,'',i,[])
        def offset(pack,values):
            return candidate_scores(pack,values,*cohorts['setup'],model,scale)[0]['maximum']
        def corrected(s,off,q):
            return np.where(s>MASK,adjust(s,.25*off)-.25*q[:,None],MASK)
        c=corrected(masked(model,ca),offset(cp,cv),query)
        # Pass only target enrollment inputs. Cross scores are column-independent.
        enroll=(ep[0],None,None,None,None,ep[-1])
        views=np.zeros_like(evv)
        views[::2]=evv[::2]
        off=offset(enroll,views)
        def cross(target,features,correction):
            z,_=candidate_scores(target,features,cp,cv[1::2],model,scale,True)
            return corrected(z,correction,query)
        bank=cross(enroll,views,off)
        single=enroll[:-1]+(enroll[-1][:22],)
        start=perf_counter()
        one=cross(single,views[:88],off[:22])
        t,h=adapt(one,24)
        elapsed=perf_counter()-start
        assert np.allclose(one,bank[:,:22],rtol=0,atol=1e-8)
        _,q,p,v,ok,_=cp
        storage=sum(a.nbytes for a in [q['low'],q['sig'],p,v,ok,cv[1::2],query])
        costs.append(dict(panel=i,extra_bank_bytes=storage,one_gallery_seconds=elapsed))
        inner=trials(c,140)
        cuts={}
        for limit in (24,36):
            for mode,n in [('first',1),('pooled',140)]:
                _,u,pairs=measurements([r[:2] for r in inner[:n]])
                assert len(pairs)==6116*n and len(u[0])==236*n
                cuts[mode,limit]=[thresholds(pairs,u,limit)]*140
            cuts['adapt',limit]=[adapt(bank[:,(j+np.arange(22))%140],limit) for j in range(140)]
        # Evaluate only after all gates are frozen.
        qe=query_offsets(ep,evv,cohorts['all'][0],fit_values,model,scale,'',i,[])
        block=trials(corrected(masked(model,ev),off,qe),140)
        for (mode,limit),gates in cuts.items():
            counts=[audit([b],'sum',t,h) for b,(t,h) in zip(block,gates)]
            for scope,n in [('first',1),('all',140)]:
                d={k:sum(r[k] for r in counts[:n]) for k in counts[0] if k not in ['ever','ids']}
                if mode=='first':
                    assert all(int(prior[str(limit),scope,str(i)][k])==v for k,v in d.items())
                d['raw_hits']=d['rank']-d['raw_reject']
                t,h=np.array(gates[:n]).T
                rows.append(dict(mode=mode,limit=limit,scope=scope,panel=i,t=t.mean(),h=h.mean(),
                                 t_sd=t.std(),h_sd=h.std(),**d))
        print(i,flush=True)
    for mode,limit in cuts:
        for scope in ['first','all']:
            group=[r for r in rows if (r['mode'],r['limit'],r['scope'])==(mode,limit,scope)]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[8:]}
            rows.append(dict(mode=mode,limit=limit,scope=scope,panel='pooled',t='',h='',t_sd='',h_sd='',**d))
            print(mode,limit,scope,d['correct'],d['unknown'],d['false_pairs'],d['raw_hits'],d['wrong'])
    save(ROOT/'gallery-cal.csv',rows)
    save(ROOT/'gallery-cal-cost.csv',costs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
