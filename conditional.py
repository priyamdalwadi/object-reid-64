"""Measure gallery vetoes calibrated after raw filtering."""
from exact_gallery import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                           audit,threadpool_limits,load_inputs,candidate_scores,
                           measurements,query_offsets,selector_for,MASK,law,cut,
                           checks,comb,combinations)
from chroma_height import colors
from failure import outcomes

BUDGETS=(3,4,6,12,24)


def conditional(parts,limit,t):
    selected=[]
    raw=0
    for v,u,n in parts:
        keep=u>=t
        raw+=int(keep.sum())*n
        selected.append((v[keep],u[keep],n))
    h,m,a=cut(selected,limit,t)
    assert a==m<=min(raw,limit)
    assert (h==-np.inf)==(raw<=limit)
    return h,raw,a


def check():
    checks()
    x=np.array([[6,5,5,4,2,1,MASK],[6,6,5,4,2,MASK,MASK],[7]+[MASK]*6],float)
    for size in (2,3,5,7):
        parts=list(law(x,size,.5))
        for t in [0.,5.,6.,9.]:
            scores=[]
            for row in x:
                for sub in combinations(row,size):
                    a,b=sorted(sub,reverse=True)[:2]
                    if a>b>MASK and a>=t:
                        scores.append(a+.5*(a-b))
            for limit in [0,2,len(scores)//2,len(scores)]:
                h,r,a=conditional(parts,limit,t)
                expected=np.nextafter(sorted(scores,reverse=True)[limit],np.inf) if len(scores)>limit else -np.inf
                assert h==expected and r==len(scores) and a==sum(v>=h for v in scores)


def settings(c):
    cal=[gallery(c,0)[:2]]
    _,u,p=measurements(cal)
    assert len(p)==6116 and len(u[0])==236
    assert not (((cal[0][1]>MASK).sum(1))==1).any()
    valid=u[1]>0
    first=[((u[0]+.5*u[1])[valid],u[0][valid],1)]
    t=np.nextafter(np.sort(p)[-25],np.inf)
    h=gates(cal,.5)[1]
    r=first[0][1]>=t
    yield 'original',24,t,h,r.sum()/236,(r&(first[0][0]>=h)).sum()/236
    z=c[np.arange(140)!=np.arange(280)[:,None]//2].reshape(280,139)
    total=280*comb(139,22)
    for pairs,parts,den,limits in [
            (p,first,236,[('first',2)]),
            (z.ravel(),list(law(z,22,.5)),total,[('exact-two',total*2//236),('exact-strict',(total-1)//100)])]:
        ordered=np.sort(pairs)
        prev=np.inf
        for k in BUDGETS:
            t=np.nextafter(ordered[-1-len(pairs)*k//6116],np.inf)
            assert t<=prev and (pairs>=t).sum()*6116<=len(pairs)*k
            prev=t
            for name,limit in limits:
                h,raw,a=conditional(parts,limit,t)
                yield name,k,t,h,raw/den,a/den


def run():
    check()
    rows=[]
    old=np.load(ROOT/'physical.npz')
    banks=dict(colors(old,[]))
    memo={}
    bases={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'chroma-height.csv').open())}
    for neural,selector in [('2026-gaussian',None),('eig-16',selector_for('eig',16,[],bases))]:
        for color in ('original','uniform'):
            tables=banks[color]
            mode=neural+'-'+color
            metric='twins-enum-mean' if color=='original' else 'twins-pooled-mean'
            source=load_inputs(True,True,selector,palettes=tables,
                               palette_metric=metric,local_detail=np.zeros((1680,4)),
                               dual=('original',0,None,memo))
            for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
                scores=[]
                for data,(pack,values) in zip([ca,ev],packs):
                    q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
                    off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
                    s=adjust(masked(model,data),.25*off['maximum'])
                    scores.append(np.where(data[1],s-.25*q[:,None],s))
                c,e=scores
                cuts=list(settings(c))
                block=trials(e,140)
                assert all(not ((v>MASK).sum(1)==1).any() for a,b,_,_ in block for v in (a,b))
                previous={}
                for name,k,t,h,raw,accepted in cuts:
                    hit,err,extra=outcomes(block,t,h)
                    if name=='original':
                        ref,base=hit,err
                    for scope,n in [('first',1),('all',140)]:
                        d=audit(block[:n],'sum',t,h)
                        if name=='original':
                            assert all(d[key]==int(prior[mode,scope,str(i)][key]) for key in d)
                        assert d['correct']==hit[:n].sum() and d['unknown']==err[:n].sum()
                        assert previous.get((scope,name),0)<=d['false_pairs']
                        previous[scope,name]=d['false_pairs']
                        d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                                 added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
                        rows.append(dict(mode=mode,panel=i,scope=scope,rule=name,allowance=k,
                                         t=t,h=h,cal_raw_unknown=raw,cal_unknown=accepted,**d))
                print(mode,i,flush=True)
    save(ROOT/'conditional.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
