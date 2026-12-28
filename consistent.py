"""Audit projected decoders on the same signed enrollment records."""
from tight import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                   ties,audit,threadpool_limits,load_inputs,candidate_scores,
                   measurements,query_offsets,outcomes,generate,factory,vectors,normalize)
from sign_decode import projector,recover
from time import perf_counter


def diagnostic(seed,steps,i,pack,info,logs):
    data,ok=info
    m,q,_,_,_,r=pack
    for j,(key,start,w) in enumerate([('low',0,160),('sig',20,96)]):
        p=m[key+'_proj'][:,:w]
        span=projector(p)
        signs=2.*np.unpackbits(r[ok,start:start+w//8],axis=1)-1
        e=data[key][0]
        actual=normalize(e@m[key+'_proj'])[:,:w]
        assert np.array_equal(actual>=0,signs>0)
        target=normalize(e@p)
        side=np.vstack(data[key][1:])
        query=normalize(side@p)
        assert np.max(abs(query@span-query))<1e-5
        t=perf_counter()
        decoded=signs/np.sqrt(w) if steps is None else recover(signs,span,steps)
        elapsed=perf_counter()-t
        scores=query@decoded.T
        error=abs(scores-side@e.T)
        mate=np.tile(np.eye(len(e),dtype=bool),(2,1))
        scale=np.sqrt((1+(r[ok,56+j].astype(float)-128)/127)/2).clip(.5)
        clipped=abs(scores)>scale
        prod=signs*decoded
        logs.append(dict(seed=seed,steps=str(steps),panel=i,branch=key,records=len(e),
                         shared_bytes=span.nbytes if steps is not None else 0,
                         decode_us=elapsed*1e6/len(e),cosine=(target*decoded).sum(1).mean(),
                         mate_mae=error[mate].mean(),other_mae=error[~mate].mean(),
                         sign_wrong=(prod<=0).mean(),below_margin=(prod<.3/np.sqrt(w)).mean(),
                         mate_clip=clipped[mate].mean(),other_clip=clipped[~mate].mean()))


def run():
    rows=[]
    logs=[]
    reference={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'tight.csv').open())}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup32'}))['setup32']
    for seed,steps in [(s,t) for s in range(2026,2030) for t in (None,0,8)]:
        mode=str(seed)+'-'+str(steps)
        bank={}
        choose=factory(seed,'tight',[])
        def selector(i,held,other,ref,raw,cache,mapping,test):
            result=choose(i,held,other,ref,raw,cache,mapping,test)
            if held is None:
                ok=cache['valid'].reshape(-1,4)[test].all(1)
                bank[i]=vectors(test,ref,raw,cache,mapping),ok
            return result
        source=load_inputs(True,True,selector,palettes=tables,palette_metric='twins-enum-mean',
                           local_detail=np.zeros((1680,4)),decode_steps=steps)
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
            diagnostic(seed,steps,i,packs[1][0],bank[i],logs)
            blob=packs[1][0][-1][:,:32].tobytes()
            if steps is None:
                reference['blob',i]=blob
            assert reference['blob',i]==blob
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
            win=np.where(extra[2]>extra[3],extra[1][:,:,-1],-1)
            if steps is None:
                reference[i]=hit,err,win
            old_hit,old_err,old_win=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if steps is None:
                    assert all(d[k]==int(prior[str(seed)+'-tight',scope,str(i)][k]) for k in d)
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
    save(ROOT/'consistent.csv',rows)
    save(ROOT/'consistent-coverage.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
