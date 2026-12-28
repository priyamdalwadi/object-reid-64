"""Train only the pair scorer on extra physical views. Run from CameraLab."""
from stripes import (build,compare_panel,fit,masked,frames,subset,gallery,gates,
                     np,ROOT,BASE,save,csv,development_ids,threadpool_limits,read)
from physical_transfer import logistic
from turn_limit import audit,trials


def balanced(data,miner):
    x,valid=data
    assert valid.shape in [(256,128),(64,32)]
    ids=np.arange(len(valid))//2
    pos=ids[:,None]==np.arange(valid.shape[1])
    wrong=valid&~pos
    keep=(valid&pos).any(1)
    assert wrong.sum(1)[keep].min()>=5
    mass=keep/np.bincount(ids,weights=keep)[ids].clip(1)
    mass/=mass.sum()
    neg=wrong/wrong.sum(1,keepdims=True).clip(1)
    if miner is not None:
        score=np.where(wrong,masked(miner,data),-np.inf)
        top=np.argsort(-score,axis=1,kind='stable')[:,:5]
        hard=np.zeros_like(neg)
        np.put_along_axis(hard,top,.2,axis=1)
        neg=.5*(neg+hard)
    w=.5*mass[:,None]*(pos+neg)
    assert np.isclose(w[pos].sum(),.5) and np.isclose(w[wrong].sum(),.5)
    assert not w[~valid].any()
    sel=w>0
    return x[sel],pos[sel],w[sel]


def train(groups,miner=None):
    return logistic(tuple(map(np.concatenate,zip(*(balanced(g,miner) for g in groups)))),True)


def run():
    old=np.load(ROOT/'physical.npz')
    caches=[dict(np.load(ROOT/f'native-image{s}.npz')) for s in ('','-30','-60')]
    assert set(old['ids'].ravel())==set(development_ids())
    assert all(np.array_equal(c['ids'],old['ids']) and int(c.get('start',0))==30*i
               for i,c in enumerate(caches))
    # Only neural bits from pack survive. Actual photometry comes from p.
    sources=[dict(low=c['low'],sig=c['sig'],lab=c['p'][:,:,:4].reshape(-1,16)) for c in caches]
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'turn-limit-results.csv').open())
           if r['mode']=='short' and r['gate']=='baseline'}
    rows=[]
    for i in range(3):
        test,learn,cal=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
        refs=learn[old['valid'].reshape(-1,4)[learn].all(1)][:12]
        learn=np.setdiff1d(learn,refs)
        assert len(np.unique(np.concatenate([refs,learn,cal,test])))==420
        ref=subset(sources[0],frames(refs))

        def part(ids,j=0):
            return compare_panel(build(ref,sources[j],frames(ids),caches[j]),{},-1,False)

        tr=[part(learn,j) for j in range(3)]
        ca,ev=part(cal),part(test)
        multi=train(tr)
        models=dict(short=fit({'local':tr[:1]}),full=train(tr[:1]),multi=multi,hard=train(tr,multi))
        for mode,model in models.items():
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            block=trials(masked(model,ev),140)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='short':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
    for mode in models:
        for scope in ['first','all']:
            group=[r for r in rows if r['scope']==scope and r['mode']==mode]
            assert len(group)==3
            pooled={key:sum(r[key] for r in group) for key in d}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**pooled))
            print(mode,scope,pooled['correct'],pooled['rank'],pooled['unknown'],pooled['false_pairs'])
    save(ROOT/'angle-fit.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
