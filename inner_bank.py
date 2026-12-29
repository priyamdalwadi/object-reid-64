"""Run from CameraLab after bank_self."""
from probe_interaction import evaluate,regression,enrich,np,ROOT,save,threadpool_limits
from query_margin import project,normalize,combine,FIELDS,head,batch,residuals
from segment import metric,moments,subset

ARMS=['cyclic','panel','bank','nested']


def take(d,ids):
    return subset(d,(4*ids[:,None]+np.arange(4)).ravel())


class Exclusion:
    def __init__(self):
        self.logs=[]

    def initialize(self,train,refs):
        self.train=train
        self.refs=refs
        self.source={}

    def refit(self,model,retain,nested):
        active=dict(model)
        bank={}
        for k,_,width in FIELDS:
            if nested:
                mu=model[k+'_mean']
                def pool(views):
                    return np.average([moments(normalize((v-mu).astype(float))) for v in views],
                                      axis=0,weights=list(map(len,views)))
                if k not in self.source:
                    self.source[k]=pool(list(np.split(self.train[k],6))+[d[k] for d in self.refs])
                cross=pool([d[k] for d in retain.values()])
                lam,u,_=metric(*((self.source[k]+cross)/2))
                p=np.random.default_rng(2026).normal(size=model[k+'_proj'].shape).astype('f')
                active[k+'_proj']=(((u*np.sqrt(lam))@u.T)@p).astype('f')
            raw=np.vstack([d[k] for (_,a),d in retain.items() if a==0])
            bank[k]=normalize(project(active,k,raw)[:,:width]).astype(float)
        res=residuals(bank)
        def make(d):
            return batch(active,bank,res,dict(d,lab=d['lab'][:,:16].astype('u1')),[])['centroid']
        a,b=make(self.train)
        return make,head(a),head(b)

    def __call__(self,fold,panels,target,model,bank,make,primary,secondary):
        n={c:len(d['lab'])//4 for (c,a),d in panels.items() if a==0}
        assert len(n)==4 and min(n.values())>=33 and max(n.values())<=72
        counts={cat:np.zeros(size) for cat,size in n.items()}
        for _,x,y in target:
            for arm in ARMS[1:]:
                y[arm]=np.zeros_like(y['cyclic'])
        for j in range(3):
            chosen={cat:(j*size//3+np.arange(24))%size for cat,size in n.items()}
            keep={cat:np.setdiff1d(np.arange(n[cat]),v) for cat,v in chosen.items()}
            for cat,ids in chosen.items():
                assert len(np.unique(ids))==24 and not np.intersect1d(ids,keep[cat]).size
                counts[cat][ids]+=1
            retain={k:take(d,keep[k[0]]) for k,d in panels.items()}
            for arm in ARMS[1:]:
                fn,p,s=(make,primary,secondary) if arm=='panel' else self.refit(model,retain,arm=='nested')
                for ((cat,angle),d),(_,x,y) in zip(panels.items(),target):
                    ids=chosen[cat]
                    ix=(2*ids[:,None]+[0,1]).ravel()
                    a,b=fn(take(d,ids))
                    z,u=p(a),s(b)
                    block=combine(z,u)[0]['scaled_score']
                    label=enrich((block,x[ix],{}),z,u)[2]['cyclic']
                    y[arm][ix]+=label
                    self.logs.append(dict(fold=fold,round=j,arm=arm,category=cat,start=angle,
                        remaining=n[cat]-24,bank=sum(n.values())-(0 if arm=='panel' else 96),
                        raw=label[:,0].mean(),confidence=label[:,1].mean(),
                        raw_sd=label[:,0].std(),confidence_sd=label[:,1].std()))
        for (cat,angle),(_,x,y) in zip(panels,target):
            assert counts[cat].min()>=1 and counts[cat].sum()==72
            for arm in ARMS[1:]:
                y[arm]/=np.repeat(counts[cat],2)[:,None]


def fit(source,target):
    def solve(arm):
        a=[(b,x,y['cyclic']) for b,x,y in source]
        b=[(b,x,y[arm]) for b,x,y in target]
        maps,m,_=regression(a,b,.1,True)
        return lambda x:(x-m)@maps['both']
    return {arm:solve(arm) for arm in ARMS}


if __name__=='__main__':
    with threadpool_limits(1):
        hook=Exclusion()
        evaluate(fit,'inner-bank',target_hook=hook)
        save(ROOT/'inner-bank-fit.csv',hook.logs)
