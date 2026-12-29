"""From CameraLab after neighbor_cache. Only the calibration subset trains rejection."""
from neighbor_profile import (np,read,CATS,ROOT,path,inputs,sha256,threadpool_limits,
                              fusion,table,save,audit,defaultdict)
from scipy.optimize import minimize
from scipy.special import expit

ARMS=tuple(f'{kind}{n}' for n in (8,15) for kind in ('base','double','pair'))


def details(v,g,q):
    s,_,_,_,probe=v
    n=len(s)
    i=2*probe+np.arange(2*n)%2
    j=(np.arange(n)[:,None]+s.argmax(2))%n
    def cosine(start,end,part):
        a=q[:,part]
        a=a/np.linalg.norm(a,axis=1,keepdims=True)
        b=np.unpackbits(g[:,start:end],axis=1).astype(float)*2-1
        return (a@b.T/np.sqrt(b.shape[1]))[i,j]
    a=q[i,320:336].reshape(*i.shape,4,4)
    b=g[j,48:].reshape(a.shape)
    ok=(a[...,0]>0)&(b[...,0]>0)
    assert ok.any(2).all()
    diff=(np.log1p(abs(a-b))*ok[...,None]).sum(2)/ok.sum(2)[...,None]
    return np.dstack([cosine(0,23,slice(184)),cosine(32,48,slice(192,320)),
                      diff,np.log1p(abs(q[i,-1]-(g[j,23]/42.5-3)))])


def solve(x,y,w,d,wd):
    def objective(p):
        a=x@p[:-1]+p[-1]
        b=d@p[:-1]
        r=w*(expit(a)-y)
        loss=w@(np.logaddexp(a,0)-y*a)+wd@np.logaddexp(0,-b)+.5*(p[:-1]@p[:-1])
        grad=x.T@r-d.T@(wd*expit(-b))+p[:-1]
        return loss,np.r_[grad,r.sum()]
    rng=np.random.default_rng(2026)
    start=rng.normal(size=x.shape[1]+1)*.05
    direction=rng.normal(size=len(start))
    est=(objective(start+1e-6*direction)[0]-objective(start-1e-6*direction)[0])/2e-6
    assert abs(est-objective(start)[1]@direction)<1e-5
    res=minimize(objective,np.zeros_like(start),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=500,maxls=100,ftol=1e-14,gtol=1e-8))
    assert res.success and abs(res.jac).max()<1e-4
    return res.x


class Paired:
    arms=ARMS

    def __init__(self,cb,cat,fold):
        self.cat,self.fold=cat,fold
        self.image=np.concatenate([(80*j+2*v[-1]+np.arange(80)%2).ravel()
                                   for j,v in enumerate(cb)])
        self.absent=np.tile(np.arange(80)>=44,24*40)
        assert np.array_equal(np.bincount(self.image[self.absent]),np.full(1920,18))

    def train(self,x,y,ids,arm):
        width=int(arm[-2:]) if arm.endswith('15') else 8
        if arm.startswith('base'):
            return fusion.training(x,y,ids,width)
        z=x[:,:width]
        groups=np.maximum(ids//40-2,0)
        assert np.array_equal(self.image//2%240,ids)
        def fit(mask,group):
            a,b,i=z[mask],y[mask],ids[mask]
            image=self.image[mask]
            absent=self.absent[mask]
            assert not b[absent].any()
            count=np.bincount(2*i+b,minlength=480).reshape(240,2)
            w=1/(count[i,b]*(count>0).sum(1)[i])
            scale=fusion.StandardScaler().fit(a,sample_weight=w)
            norm=scale.transform(a)
            peak=np.full(1920,-np.inf)
            np.maximum.at(peak,image[absent],a[absent,1])
            hardest=absent&(a[:,1]==peak[image])
            def average(keep):
                n=np.bincount(image[keep],minlength=1920)
                sums=np.zeros((1920,width))
                np.add.at(sums,image[keep],norm[keep])
                return sums/np.maximum(n[:,None],1),n
            good,n=average(b==1)
            bad,m=average(hardest)
            valid=n>0
            assert np.all(m[valid]>0)
            owners=np.flatnonzero(valid)//2%240
            assert set(owners)<=set(i)
            sizes=np.bincount(owners,minlength=240)
            wd=1/sizes[owners]
            d=good[valid]-bad[valid]
            if hasattr(self,'mine') and arm.startswith(('type','pooled')):
                d,wd=self.mine(arm,group,peak,valid,good,bad,wd)
            if arm.startswith('double'):
                w=w*(1+(sizes[i]>0).astype(int))
                wd=np.zeros_like(wd)
            assert np.isclose(w.sum()+wd.sum(),len(np.unique(i))+len(np.unique(owners)))
            p=solve(norm,b,w,d,wd)
            logs.append(dict(category=self.cat,fold=self.fold,arm=arm,excluded=group,
                spins=len(np.unique(i)),no_pair=len(np.unique(i))-len(np.unique(owners)),
                images=len(np.unique(image)),paired=valid.sum(),tied=((m>1)&valid).sum(),
                mass=w.sum()+wd.sum(),norm=np.linalg.norm(p[:-1])))
            return lambda q:scale.transform(q[:,:width])@p[:-1]+p[-1]
        pred=np.full(len(y),np.nan)
        for j in range(4):
            test=groups==j
            pred[test]=fit(~test,j)(x[test])
        assert np.isfinite(pred).all()
        return pred,fit(np.ones(len(y),bool),'none')


def run():
    out=defaultdict(list)
    fusion.rows,fusion.audit=[],[]
    archive=table('excluded-fusion')
    for cat in CATS:
        for fold in range(2):
            cb,tests=read(cat,fold)
            with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
                extra=[]
                for j,v in enumerate(cb+tests):
                    buf=z[f'buf{j}']
                    assert sha256(buf.tobytes()).hexdigest()==base[f'order{j}']
                    extra.append(details(v,buf,z[f'q{j}']))
            fusion.study(cat,fold,extra,out,Paired(cb,cat,fold))
            for row in fusion.rows[-48:]:
                ref,=[r for r in archive if r['width']=='8' and all(
                    r[k]==str(row[k]) for k in ('category','fold','start','scope'))]
                keys=['eligible','false_pairs','pairs','known','absent']
                if row['width']=='base8':
                    keys+=['wrong','unknown','correct']
                assert all(str(row[k])==ref[k] for k in keys)
            print(cat,fold,'verified',flush=True)
    assert len(fusion.rows)==384
    save(ROOT/'paired-rejection.csv',fusion.rows)
    save(ROOT/'paired-rejection-cal.csv',fusion.audit)
    save(ROOT/'paired-rejection-fit.csv',logs)
    audit(out,'paired-rejection',ARMS)


if __name__=='__main__':
    logs=[]
    with threadpool_limits(1):
        run()
