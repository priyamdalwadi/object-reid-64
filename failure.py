"""Leave one cue group out and attribute repeated physical errors."""
from robust import (np,BASE,ROOT,csv,save,train,masked,gates,gallery,trials,audit,main,
                    samples,optimize,ARMS,ties,scales,remap,threadpool_limits)
from physical_transfer import MASK

GROUPS=dict(global_net=[0,1],geometry=[2,3,4],light_texture=[5,7,8],color=[6,9,10],patch=[11])
assert sorted(sum(GROUPS.values(),[]))==list(range(12))


def outcomes(block,t,h):
    z=np.stack([np.vstack([a,b]) for a,b,_,_ in block])
    idx=np.argsort(z,axis=2)
    top=np.take_along_axis(z,idx[:,:,-1:],2)[:,:,0]
    second=np.take_along_axis(z,idx[:,:,-2:-1],2)[:,:,0]
    raw=top>=t
    accepted=(top>second)&raw&(top+.5*(top-second)>=h)
    right=(idx[:,:44,-1]==np.arange(44)//2)&(top[:,:44]>second[:,:44])
    hit=right&accepted[:,:44]
    return hit,accepted[:,44:],(z,idx,top,second,raw,accepted,right)


def details(i,extra,ev,model,ident,pairs,terms):
    z,idx,top,second,raw,accepted,right=extra
    gallery_ids=(np.arange(140)[:,None]+np.arange(22))%140
    q=(np.arange(140)[:,None]+np.arange(280)//2)%140
    side=np.broadcast_to(np.arange(280)%2,q.shape)
    win=gallery_ids[np.arange(140)[:,None],idx[:,:,-1]]
    runner=gallery_ids[np.arange(140)[:,None],idx[:,:,-2]]
    missing=z[:,np.arange(44),np.arange(44)//2]==MASK
    assert not (missing&right).any()
    ka=accepted[:,:44]
    categories=dict(hit=ka&right,invalid=missing,misrank=~missing&~right,
                    raw=right&~raw[:,:44],confidence=right&raw[:,:44]&~ka)
    assert (sum(v.astype(int) for v in categories.values())==1).all()
    categories['wrong']=ka&~right
    unknown=accepted[:,44:]
    targets=np.zeros((140,140,2),int)
    np.add.at(targets,(q[:,44:][unknown],win[:,44:][unknown],side[:,44:][unknown]),1)
    for a,b in zip(*np.nonzero(targets.sum(2))):
        opportunity=int(((gallery_ids==b).any(1)&~(gallery_ids==a).any(1)).sum())
        assert a!=b and targets[a,b].max()<=opportunity
        pairs.append(dict(panel=i,source=a,target=b,plus=targets[a,b,0],minus=targets[a,b,1],
                          opportunities_per_direction=opportunity,reciprocal=int(targets[b,a].any())))
    for a in range(140):
        for s in range(2):
            k=(q[:,:44]==a)&(side[:,:44]==s)
            u=(q[:,44:]==a)&(side[:,44:]==s)
            assert k.sum()==22 and u.sum()==118
            ident.append(dict(panel=i,slot=a,angle=90+180*s,known=k.sum(),absent=u.sum(),
                              unknown=unknown[u].sum(),targeted=targets[:,a,s].sum(),
                              **{key:v[k].sum() for key,v in categories.items()}))
    coef,bias,scale=model
    intercept=bias+scale.mean_@coef
    def contributions(candidate):
        v=(ev[0][2*q+side,candidate]-scale.mean_)*coef
        return np.stack([v[:,:,cols].sum(2) for cols in GROUPS.values()],axis=2)
    x=contributions(win)
    gap=.5*(x-contributions(runner))
    valid=second>MASK
    assert np.allclose((x.sum(2)+intercept)[valid],top[valid])
    assert np.allclose(gap.sum(2)[valid],.5*(top-second)[valid])
    for key in ['hit','raw','confidence','misrank','unknown','rejected']:
        sl=slice(44,None) if key in ['unknown','rejected'] else slice(44)
        take=unknown if key=='unknown' else ~unknown if key=='rejected' else categories[key]
        take=take&valid[:,sl]
        if take.any():
            d=dict(panel=i,outcome=key,count=take.sum(),intercept=intercept)
            for name,data in [('winner',x),('half_gap',gap)]:
                d.update({name+'_'+k:v for k,v in zip(GROUPS,data[:,sl][take].mean(0))})
            terms.append(d)


def run():
    rows,ident,pairs,terms=[],[],[],[]
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'robust.csv').open()) if r['mode']=='log'}
    def observe(label,i,fit,ca,ev,unused):
        if label!='four':
            return
        scale=scales(fit).clip(1)
        data=[remap(part,'log',scale) for part in [*fit,ca,ev]]
        for mode in ['none',*GROUPS]:
            keep=[j for j in range(12) if j not in GROUPS.get(mode,[])]
            *tr,c,e=[(np.delete(x,GROUPS[mode],axis=2),ok) if mode!='none' else (x,ok) for x,ok in data]
            assert e[0].shape[-1]==len(keep)
            base=train(tr)
            model=optimize(samples(tr,base[2]),base,ARMS['neg5'],{})
            t,h=gates([gallery(masked(model,c),0)[:2]],.5)
            block=trials(masked(model,e),140)
            hit,unknown,extra=outcomes(block,t,h)
            if mode=='none':
                saved=hit,unknown
                details(i,extra,e,model,ident,pairs,terms)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d['ties']=ties(block[:n])
                assert d['correct']==hit[:n].sum() and d['unknown']==unknown[:n].sum()
                if mode=='none':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                d.update(rescued=(hit&~saved[0])[:n].sum(),lost=(~hit&saved[0])[:n].sum(),
                         added=(unknown&~saved[1])[:n].sum(),removed=(~unknown&saved[1])[:n].sum())
                rows.append(dict(drop=mode,scope=scope,panel=i,t=t,h=h,**d))
    main(True,head_review=observe)
    for mode in ['none',*GROUPS]:
        for scope in ['first','all']:
            group=[r for r in rows if r['drop']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(drop=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'])
    for suffix,out in [('results',rows),('slots',ident),('pairs',pairs),('terms',terms)]:
        save(ROOT/f'failure-{suffix}.csv',out)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
