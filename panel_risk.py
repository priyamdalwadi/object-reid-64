"""Run after cue_ablation.py in CameraLab."""
from pose_fold import (split,coverage,table,read,subset,datasets,np,save,ROOT,
                       StandardScaler,scores,evaluate,threadpool_limits,encoder,rotate,ANGLES)
from lookalikes import fit

from scipy.special import expit
from scipy.optimize import minimize


def train_head(x,arm,logs):
    truth=np.arange(480)//2
    j=np.arange(240)
    same=truth[:,None]==j
    within=truth[:,None]//40==j//40
    blocks=[]
    for i in range(6 if arm=='panel' else 1):
        mask=within if arm!='panel' else within & (j//40==i)
        for genuine,fraction in [(True,.15),(False,.01)]:
            q,g=np.where(mask & (same==genuine))
            blocks.append((i,genuine,fraction,q,g,x[q,g]*(-1 if genuine else 1)))
    def objective(u):
        w=u[:16]
        grad=np.zeros_like(u)
        grad[:15]=w[:15]/480
        cost=.5*w[:15]@grad[:15]
        for h,(_,_,f,_,_,a) in enumerate(blocks,16):
            z=a@w
            b=(np.logaddexp(0,z)-u[h])/.02
            cost+=(u[h]+.02*np.logaddexp(0,b).mean()/f)/len(blocks)
            r=expit(b)/f
            grad[h]=(1-r.mean())/len(blocks)
            grad[:16]+=a.T@(r*expit(z))/(len(a)*len(blocks))
        return cost,grad
    if arm=='base':
        w,info=fit(x,'smooth',None)
        check,grad=info['check'],info['gradient']
    else:
        u=np.r_[np.zeros(16),np.full(len(blocks),.75)]
        v=u+np.linspace(-.02,.02,len(u))
        diff=[(objective(v+d)[0]-objective(v-d)[0])/2e-6 for d in np.eye(len(u))*1e-6]
        check=max(abs(diff-objective(v)[1]))
        r=minimize(objective,u,jac=True,method='L-BFGS-B',
                   options=dict(ftol=1e-15,gtol=1e-9,maxiter=2000,maxcor=40))
        grad=max(abs(r.jac))
        assert check<1e-6 and r.success and grad<1e-5,(check,r.message,grad)
        w=r.x[:16]
    for i,genuine,f,q,g,a in blocks:
        ix=np.argsort(-(a@w),kind='stable')[:int(np.ceil(f*len(q)))]
        logs.append(dict(arm=arm,panel=i if arm=='panel' else 'all',genuine=int(genuine),
                         rows=len(ix),probes=len(set(q[ix]//2)),targets=len(set(g[ix])),
                         gradient=grad,check=check,norm=np.linalg.norm(w[:-1])))
    return w


def run(observer=None):
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    base=encoder(train)
    cal=[fetch(ix[40:80]) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    x=base(train)
    calibration=list(map(base,cal))
    panels={k:base(d) for k,d in test.items()}
    rows,logs=[],[]
    scale=StandardScaler().fit(x.reshape(-1,15))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    for arm in ['base','global','panel']:
        w=train_head(design(x),arm,logs)
        blocks=[scores(design(v)@w,0) for v in calibration]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for (group,cat,angle),v in panels.items():
            mat=design(v)
            z=mat@w
            if observer is not None:
                observer(arm,group,cat,angle,z,t,h)
            for row in evaluate(z,t,h):
                if arm=='base':
                    prior,=[r for r in table('pose-fold') if r['fit']==r['cal']=='1' and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==.08585870779414241 and h==6.663939191081735
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
    assert len(rows)==132
    save(ROOT/'panel-risk.csv',rows)
    save(ROOT/'panel-risk-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
