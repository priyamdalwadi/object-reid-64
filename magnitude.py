"""Compare nested sign and magnitude codes."""
from candidate import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                       ties,audit,threadpool_limits,load_inputs,candidate_scores)
from quarter_final import measurements
from two_way import query_offsets
from failure import outcomes


def run():
    rows=[]

    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'two-way-gates.csv').open())
           if r['limit']=='24' and r['beta']=='0.5'}
    modes=[(seed,codec) for seed in range(2026,2030) for codec in ('full','short','two')]
    for choice in modes:
        mode='%d-%s'%choice
        def select_map(*args):
            return choice
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in load_inputs(True,True,select_map):
            scores=[]
            r=packs[1][0][-1]
            assert r.shape==(140,64) and r.dtype==np.uint8
            for k,start,w in [('low',0,20),('sig',20,12)]:
                hi=np.unpackbits(r[:,start+w//2:start+w],axis=1)
                if choice[1]=='two':
                    print(i,k,'high',hi.mean(),flush=True)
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
                if mode=='2026-full':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'],flush=True)
    save(ROOT/'magnitude.csv',rows)



if __name__=='__main__':
    with threadpool_limits(1):
        run()
