"""Compare local end-band summaries at a fixed four bytes."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate)
from turn_input import load,cv2


from palette_views import code,endpoints
from record64 import normalize


def check(old,tables,logs):
    for i in range(3):
        e=tables[i][560*i:560*(i+1):2].reshape(-1,2,24)
        e=e[e.any(2).all(1)]
        digits=np.rint(15*np.sqrt(e.mean(1)))
        unit=normalize(digits)
        field=code(e)
        reverse=code(e[:,::-1])
        assert field.shape==(len(e),4) and field.dtype==np.uint8
        a,tv,d=endpoints(unit,field)
        b,other,_=endpoints(unit,reverse)
        assert np.array_equal(tv,other) and np.allclose(a,b[::-1])
        changed=(e[:,0]!=e[:,1]).any(1)
        assert np.all((field[changed,:3]^reverse[changed,:3])==255)
        logs.append(dict(panel=i,valid=len(e),zeros=(digits==0).sum(),bins=digits.size,
                         clipped=(d<tv/2).sum(),collapsed=(d==0).sum(),mean_tv=tv.mean()))


def run():
    rows=[]
    logs=[]
    reference={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'rim.csv').open())
           if r['mode'] in ('outline','empty')}
    recurring=np.zeros((3,140,140),bool)
    for r in csv.DictReader((BASE/'recurring-details.csv').open()):
        recurring[int(r['panel']),int(r['source']),int(r['target'])]=True
    assert recurring.sum()==28
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup24'}))['setup24']
    check(old,tables,logs)
    for mode in ['outline','empty','max','min','variation','all']:
        detail=None if mode=='outline' else np.zeros((1680,4))
        metric='log' if mode in ('outline','empty') else 'views-'+mode
        source=load_inputs(True,True,palettes=tables,palette_metric=metric,local_detail=detail)
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
            if mode=='empty':
                assert scale[2]==1 and model[0][4]==0
                assert all(not part[0][:,:,4].any() for part in [ca,ev])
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
            if mode=='outline':
                reference[i]=hit,err
            old_hit,old_err=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode in ('outline','empty'):
                    assert all(d[k]==int(prior[mode,scope,str(i)][k]) for k in d)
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
    save(ROOT/'polarity.csv',rows)
    save(ROOT/'polarity-coverage.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
