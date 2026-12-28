"""Test signed pulse codes on the learned feature subspace."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate)
from select_bits import vectors
from record64 import normalize


from scipy.linalg import qr
from time import perf_counter
from pyramid_codec import encode,decode,K
from tight import factory


def selector_for(kind,width,logs,bases):
    def selector(i,held,other,ref,raw,cache,mapping,test):
        result={}
        if held is None:
            assert not np.intersect1d(test,other).size
            check=vectors(test,ref,raw,cache,mapping)
        for key,w in [('low',width),('sig',32-width)]:
            ident=kind,i,tuple(other),key
            if ident not in bases:
                mat=mapping[key].astype(float)
                lam,v=np.linalg.eigh(mat)
                assert (lam>lam[-1]*1e-6).sum()==64 and lam[0]>=-lam[-1]*1e-6
                b=v[:,-64:][:,::-1] if kind=='eig' else qr(mat,pivoting=True)[0][:,:64]
                b=(b*np.sign(b[abs(b).argmax(0),np.arange(64)])).astype('f')
                assert np.max(abs(b.T@b-np.eye(64)))<2e-6
                assert np.linalg.norm(mat-b@(b.T@mat))<1e-5*np.linalg.norm(mat)
                bases[ident]=b
            b=bases[ident]
            result[key]=(b,w)
            if held is not None:
                continue
            e,a,c=check[key].astype(float)
            q=np.vstack([a,c])
            base=q@e.T
            u=normalize(q@b)
            x=normalize(e@b)
            parity=abs(base-u@x.T).max()
            assert parity<2e-6,parity
            words=encode(x,w)
            start=perf_counter()
            y=decode(words)
            us=(perf_counter()-start)*1e6/len(y)
            error=abs(base-u@normalize(y.astype(float)).T)
            mate=np.tile(np.eye(len(e),dtype=bool),(2,1))
            for label,mask in [('mate',mate),('other',~mate)]:
                logs.append(dict(kind=kind,width=width,panel=i,branch=key,group=label,
                                 pairs=mask.sum(),max_error_continuous=parity,
                                 mae=error[mask].mean(),shared_bytes=b.nbytes,pulses=K[w],
                                 active=np.count_nonzero(y)/len(y),decode_us=us))
        return dict(pyramid=result)
    return selector


def run():
    rows=[]
    logs=[]
    reference={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'tight.csv').open())}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup32'}))['setup32']
    memo={}
    bases={}
    arms=[(f'{s}-gaussian',factory(s,'gaussian',[])) for s in range(2026,2030)]
    arms.extend((f'{k}-{w}',selector_for(k,w,logs,bases)) for k in ('eig','qr') for w in (20,16,12))
    for mode,selector in arms:
        source=load_inputs(True,True,selector,palettes=tables,
                           palette_metric='twins-enum-mean',local_detail=np.zeros((1680,4)),
                           dual=('original',0,None,memo))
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
            if mode=='2026-gaussian':
                reference[i]=hit,err,win
            old_hit,old_err,old_win=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode.endswith('gaussian'):
                    assert all(d[k]==int(prior[mode,scope,str(i)][k]) for k in d)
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
    save(ROOT/'pyramid.csv',rows)
    save(ROOT/'pyramid-coverage.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
