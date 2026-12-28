"""Test polar projection frames on the learned feature subspace."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate)
from select_bits import vectors
from record64 import normalize


def factory(seed,kind,logs):
    def selector(i,held,other,ref,raw,cache,mapping,test):
        result={}
        bases={}
        for key,w,full in [('low',160,256),('sig',96,128)]:
            mat=mapping[key].astype(float)
            lam,v=np.linalg.eigh(mat)
            assert (lam>lam[-1]*1e-6).sum()==64 and lam[0]>=-lam[-1]*1e-6
            u=v[:,-64:]
            bases[key]=u
            p=np.random.default_rng(seed).normal(size=(len(mat),full)).astype('f')[:,:w]
            if kind=='tight':
                a,s,b=np.linalg.svd(u.T@p,full_matrices=False)
                assert s.min()>s.max()*1e-8
                p=(np.sqrt(w)*u@(a@b)).astype('f')
                f=p.astype(float)/np.sqrt(w)
                assert np.max(abs(f@f.T-u@u.T))<1e-6
            result[key]=p.copy()
        if held is None:
            assert not np.intersect1d(test,other).size
            check=vectors(test,ref,raw,cache,mapping)
            for key,p in result.items():
                u=bases[key]
                data=check[key].astype(float)
                residual=np.linalg.norm(data-data@u@u.T,axis=2).max()
                e=data[0]
                q=np.vstack(data[1:])
                base=q@e.T
                projected=normalize(q@p)
                continuous=projected@normalize(e@p).T
                signed=projected@np.where(e@p>=0,1.,-1.).T/np.sqrt(p.shape[1])
                mate=np.tile(np.eye(len(e),dtype=bool),(2,1))
                for label,mask in [('mate',mate),('other',~mate)]:
                    logs.append(dict(seed=seed,kind=kind,panel=i,branch=key,group=label,
                                     pairs=mask.sum(),max_residual=residual,
                                     continuous_mae=abs(continuous-base)[mask].mean(),
                                     signed_mae=abs(signed-base)[mask].mean(),
                                     near_unit=(abs(signed[mask])>=.99).sum()))
        return result
    return selector


def run():
    rows=[]
    logs=[]
    reference={}
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'twins.csv').open())
           if r['mode']=='enum32-mean'}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup32'}))['setup32']
    for seed,kind in [(s,k) for s in range(2026,2030) for k in ['gaussian','tight']]:
        mode=str(seed)+'-'+kind
        source=load_inputs(True,True,factory(seed,kind,logs),palettes=tables,
                           palette_metric='twins-enum-mean',local_detail=np.zeros((1680,4)))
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
            hit,err,extra=outcomes(block,t,h)
            win=np.where(extra[2]>extra[3],extra[1][:,:,-1],-1)
            if kind=='gaussian':
                reference[i]=hit,err,win
            old_hit,old_err,old_win=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='2026-gaussian':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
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
    save(ROOT/'tight.csv',rows)
    save(ROOT/'tight-coverage.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
