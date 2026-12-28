"""Tail weighting over individual views versus physical training identities."""
from failure import (np,BASE,ROOT,csv,save,train,masked,gates,gallery,trials,audit,main,
                     samples,optimize,ties,scales,remap,threadpool_limits,outcomes)

MODES=['original','row15','id15','row30','id30']


def run(augmented=False):
    rows=[]
    logs=[]
    prefix='warp-risk' if augmented else 'id-risk'
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/('warp.csv' if augmented else 'robust.csv')).open()) if r['mode']==('augment' if augmented else 'log')}

    def observe(label,i,fit,ca,ev,unused):
        if label!='four':
            return
        scale=scales(fit).clip(1)
        *tr,c,e=[remap(part,'log',scale) for part in [*fit,ca,ev]]
        review(i,tr,c,e,None)

    def review(i,tr,c,e,flags):
        base=train(tr)
        for mode in MODES:
            groups=samples(tr,base[2])
            x,w,q,g=groups[True]
            count=np.bincount(q,minlength=128)
            log=dict(mode=mode,panel=i,zero=(count==0).sum(),one=(count==1).sum(),two=(count==2).sum())
            arms={False:.05}
            if mode!='original':
                weight=1/count[q]
                groups[True]=x,weight/weight.sum(),q,g
                arms[True]=int(mode[-2:])/100
            model=optimize(groups,base,arms,log,by_id=mode.startswith('id'))
            logs.append(log)
            t,h=gates([gallery(masked(model,c),0)[:2]],.5)
            block=trials(masked(model,e),140)
            hit,unknown,_=outcomes(block,t,h)
            if mode=='original':
                ref=hit
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d['ties']=ties(block[:n])
                if mode=='original':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                if flags is not None:
                    d.update(large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                    if mode=='original':
                        assert d['large_hits']==int(prior[scope,str(i)]['large_hits'])
                ids=(np.arange(n)[:,None]+np.arange(22))%140
                hits=np.bincount(ids.ravel(),weights=hit[:n].reshape(n,22,2).sum(2).ravel(),minlength=140)
                seen=np.bincount(ids.ravel(),minlength=140)>0
                assert hits.sum()==d['correct']
                d.update(both=hit[:n].reshape(-1,2).all(1).sum(),never=((hits==0)&seen).sum(),
                         perfect=(hits==(2 if n==1 else 44)).sum(),
                         rescued=(hit&~ref)[:n].sum(),lost=(ref&~hit)[:n].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
    if augmented:
        from warp import run as study
        study(review)
    else:
        main(True,head_review=observe)
    for mode in MODES:
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['both'],d['never'])
    save(ROOT/(prefix+'.csv'),rows)
    save(ROOT/(prefix+'-fit.csv'),logs)


if __name__=='__main__':
    with threadpool_limits(1):
        import sys
        run('--augmented' in sys.argv)
