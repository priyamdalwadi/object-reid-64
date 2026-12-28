"""Compare pooled 128-bit color codes to two independent halves."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate)
from twin_codec import encode,decode,score,normalize
from time import perf_counter


def check(i,v,kind,logs):
    n=v.shape[1]
    views=v[560*i:560*(i+1)]
    e=views[::2].reshape(-1,2,n)
    e=e[e.any(2).all(1)]
    code,d=encode(e,kind)
    start=perf_counter()
    found=decode(code,n,kind)
    elapsed=perf_counter()-start
    assert np.array_equal(found,d)
    flip,_=encode(e[:,::-1],kind)
    assert np.array_equal(flip,code if kind!='enum' else code.reshape(-1,2,8)[:,::-1].reshape(-1,16))
    roots=normalize(np.sqrt((normalize(found.astype(float))**2).sum(1)))
    mean=e.mean(1)
    assert np.allclose((roots**2).sum(1),roots.any(1))
    err=1-(np.sqrt(mean)*roots).sum(1)
    logs.append(dict(panel=i,bins=n,kind=kind,records=len(e),empty=(~roots.any(1)).sum(),
                     nonzero=(mean>0).sum(),lost=((mean>0)&(roots==0)).sum(),
                     lost_mass=np.where(roots==0,mean,0.).sum()/len(e),
                     mean_squared_hellinger=err.mean(),decode_us_per_record=elapsed*1e6/len(e)))


def verify():
    from twin_codec import POOLED,comb,rank,unrank
    for n,k in POOLED.items():
        for pos,expected in [(0,comb(n+k-1,n-1)),(n-1,1)]:
            row=[0]*n
            row[pos]=k
            word=rank(row,16)
            assert int.from_bytes(word,'little')==expected and unrank(word,n)==row
        assert unrank(bytes(16),n)==[0]*n
        e=np.full((1,2,n),1/n)
        _,d=encode(e,'pooled')
        assert np.array_equal(d[0,0],k//n+(np.arange(n)<k%n))


def run():
    rows=[]
    logs=[]
    reference={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'twins.csv').open())
           if r['mode']=='enum32-mean'}
    recurring=np.zeros((3,140,140),bool)
    for r in csv.DictReader((BASE/'recurring-details.csv').open()):
        recurring[int(r['panel']),int(r['source']),int(r['target'])]=True
    assert recurring.sum()==28
    old=np.load(ROOT/'physical.npz')
    verify()
    widths=(24,32,48,64,96)
    banks=dict(generate(old,None,{'setup'+str(n) for n in widths},widths=widths))
    for kind,n in [('enum',32),('plain',32),('plain',64)]+[('pooled',n) for n in widths]:
        tables=banks['setup'+str(n)]
        mode=kind+str(n)
        metric='twins-'+kind+'-mean'
        detail=np.zeros((1680,4))
        for i in range(3):
            check(i,tables[i],kind,logs)
        source=load_inputs(True,True,palettes=tables,palette_metric=metric,local_detail=detail)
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
            if kind=='enum':
                reference[i]=hit,err
            old_hit,old_err=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if kind=='enum':
                    assert all(d[k]==int(prior['enum32-mean',scope,str(i)][k]) for k in d)
                shift,idx=np.nonzero(err[:n])
                a=(shift+22+idx//2)%140
                b=(shift+extra[1][shift,44+idx,-1])%140
                d['recurring']=recurring[i,a,b].sum()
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
    save(ROOT/'pooled.csv',rows)
    save(ROOT/'pooled-coverage.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
