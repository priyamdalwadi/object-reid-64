"""Branch-specific compression at fixed record size."""
from pyramid import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate,selector_for)
from clean_bounds import prepare


def branch(mode,bases):
    width=int(mode[2:])
    select=selector_for('eig',width,[],bases)
    def selector(*args):
        arms=select(*args)['pyramid']
        for k,kind in zip(('low','sig'),mode[:2]):
            b,w=arms[k]
            assert kind in ('P','G')
            if kind=='G':
                arms[k]=(None,w)
        return dict(pyramid=arms)
    return selector


def run():
    rows=[]
    memo={}
    bases={}
    reference={}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,None,{'setup32'}))['setup32']
    bounds=prepare(old)[0]['majority'][0]
    controls={'PP16':'eig-16','GG20':'2026-gaussian'}
    prior={(r['neural'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'clean-bounds.csv').open())
           if r['state']=='clean' and r['method']=='majority'}
    for mode in ['PP16','GG20','PG16','GP16','GG16','PP20','PG20','GP20']:
        selector=branch(mode,bases)
        metric='twins-enum-mean'
        source=load_inputs(True,True,selector,palettes=tables,
                           palette_metric=metric,local_detail=np.zeros((1680,4)),
                           dual=('original',0,None,memo),row_bounds=(bounds,True))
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
            if mode=='PP16':
                reference[i]=hit,err,win
            old_hit,old_err,old_win=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode in controls:
                    assert all(d[k]==int(prior[controls[mode],scope,str(i)][k]) for k in d)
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
    save(ROOT/'mixed-codec.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
