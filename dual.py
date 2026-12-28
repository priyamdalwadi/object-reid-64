"""Compare local and global partitions of a DINO fingerprint."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate)
from twin_codec import encode


def run():
    rows=[]
    controls={}
    reference={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'twins.csv').open())
           if r['mode']=='enum32-mean'}
    recurring=np.zeros((3,140,140),bool)
    for r in csv.DictReader((BASE/'recurring-details.csv').open()):
        recurring[int(r['panel']),int(r['source']),int(r['target'])]=True
    assert recurring.sum()==28
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup32'}))['setup32']
    cache=np.load(ROOT/'layers.npz')
    assert np.array_equal(cache['ids'],old['ids'])
    memo={}
    arms=[('original',0)]+[(k,n) for k in ['pad','global','6mean','12mean','12sd'] for n in [32,64]]
    for branch,width in arms:
        mode=branch+str(width)
        features=None if branch in ('original','pad','global') else {k:cache[k+branch] for k in ['native','thin','wide']}
        source=load_inputs(True,True,palettes=tables,palette_metric='twins-enum-mean',
                           local_detail=np.zeros((1680,4)),dual=(branch,width,features,memo))
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
            for j,(pack,values) in enumerate(packs):
                r=pack[-1]
                colors=encode(values[::2].reshape(-1,2,32),'enum')[0]
                fields=np.hstack([r[:,20:44],r[:,56:60],colors])
                if branch=='original':
                    controls[i,j]=fields,r[:,:20]
                saved,signs=controls[i,j]
                count=20 if branch=='global' else 20-width//8
                assert np.array_equal(saved,fields) and np.array_equal(signs[:,:count],r[:,:count])
                assert len(model[0])==(12 if branch in ('original','pad') else 13)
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
            if branch=='original':
                reference[i]=hit,err
            old_hit,old_err=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if branch=='original':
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
    save(ROOT/'dual.csv',rows)



if __name__=='__main__':
    with threadpool_limits(1):
        run()
