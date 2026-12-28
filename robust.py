"""Replace selected log1p distances by robust transformations."""
from invariant import (np,ROOT,BASE,save,csv,threadpool_limits,train,masked,gates,
                       gallery,trials,audit,main)
from tail_risk import samples,optimize,ARMS,ties
from angle_fit import balanced

MODES=['original','ratio','exp','log','ratio_color','exp_color']


def scales(fit):
    x,y,w=map(np.concatenate,zip(*(balanced(d,None) for d in fit)))
    d=np.expm1(x[y,2:11])
    assert d.min()>=0
    result=[]
    for column in d.T:
        idx=np.argsort(column,kind='stable')
        cum=np.cumsum(w[y][idx])
        result.append(column[idx[np.searchsorted(cum,.75*cum[-1])]])
    return np.array(result)


def remap(data,mode,scale):
    if mode=='original':
        return data
    x,ok=data
    out=x.copy()
    first=5 if mode.endswith('_color') else 2
    z=np.expm1(x[:,:,first:11])/scale[first-2:]
    kind=mode.split('_')[0]
    if kind=='ratio':
        v=z/(1+z)
    elif kind=='exp':
        v=-np.expm1(-z)
    else:
        assert kind=='log'
        v=np.log1p(z)
    out[:,:,first:11]=v
    assert np.isfinite(out).all()
    return out,ok


def run():
    rows=[]
    info=[]
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'tail-risk.csv').open())
           if r['mode']=='four' and r['arm']=='neg5'}

    def observe(label,i,fit,ca,ev,unused):
        if label!='four':
            return
        q=scales(fit)
        scale=q.clip(1)
        for mode in MODES:
            *tr,c,e=[remap(part,mode,scale) for part in [*fit,ca,ev]]
            base=train(tr)
            model=optimize(samples(tr,base[2]),base,ARMS['neg5'],{})
            t,h=gates([gallery(masked(model,c),0)[:2]],.5)
            block=trials(masked(model,e),140)
            features=e[0][e[1]]
            for j,name in enumerate(['height','position','shape','light','chroma','lap','grad','a','b']):
                channel=features[:,j+2]
                bounded=mode.startswith(('exp','ratio')) and (j>=3 or not mode.endswith('_color'))
                info.append(dict(mode=mode,panel=i,channel=name,quantile=q[j],scale=scale[j],
                                 floor=int(q[j]<1),eligible=len(channel),distinct=len(np.unique(channel)),
                                 saturated=(channel>=.99).sum() if bounded else ''))
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d['ties']=ties(block[:n])
                if mode=='original':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))

    main(True,head_review=observe)
    for mode in MODES:
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'])
    save(ROOT/'robust.csv',rows)
    save(ROOT/'robust-scales.csv',info)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
