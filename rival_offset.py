"""From CameraLab after dual_gate."""
from dual_gate import combine,prepare,match,table,save,ROOT,np,threadpool_limits,StandardScaler
from selective import head
from scipy.special import expit
from scipy.optimize import minimize


def rivals(x,z):
    n,m=z.shape
    assert n==2*m and x.shape==(n,m,30)
    i=np.arange(n)
    mate=i//2
    masked=z.copy()
    masked[i,mate]=-np.inf
    first,second=np.argsort(-masked,kind='stable')[:,:2].T
    assert ((first!=mate)&(second!=mate)).all()
    offset=np.r_[z[i,mate]-z[i,first],z[i,first]-z[i,second]]*.5
    return np.vstack([x[i,mate],x[i,first]]),offset,np.repeat([1.,-1.],n)


def fit(samples,weights,width):
    x,b,y=[np.concatenate(a) for a in zip(*samples)]
    x=np.column_stack([x[:,:width],np.ones(len(y))])
    w=np.concatenate([np.full(len(s[1]),480*v/len(s[1])) for v,s in zip(weights,samples)])
    assert np.isclose(w.sum(),480) and np.isclose(w@y,0)
    def loss(a):
        v=-y*(x@a+b)
        g=x.T@(-y*w*expit(v))
        g[:-1]+=a[:-1]
        return w@np.logaddexp(0,v)+.5*(a[:-1]@a[:-1]),g
    a=np.linspace(-.1,.1,width+1)
    fd=[(loss(a+e)[0]-loss(a-e)[0])/2e-5 for e in 1e-5*np.eye(len(a))]
    assert np.allclose(fd,loss(a)[1],atol=1e-5)
    res=minimize(loss,np.zeros_like(a),jac=True,method='L-BFGS-B',
                 options=dict(ftol=1e-14,gtol=1e-8,maxiter=1000))
    assert res.success and abs(res.jac).max()<.001
    return lambda v:v[2][:,:,:width]@res.x[:-1]+res.x[-1]


def run():
    model,transforms,train,cal,halves=prepare()
    prior=[r for r in table('dual-gate') if r['arm']=='scaled_score']
    rows=[]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        def batch(d):
            r=match(model,d,None,{})
            return r['replace'],r['scaled']
        raw,scaled=batch(train)
        primary,secondary=head(raw),head(scaled)
        scaler=StandardScaler().fit(np.dstack([scaled,raw]).reshape(-1,30))
        def features(r,s):
            return primary(r),secondary(s),(np.dstack([s,r])-scaler.mean_)/scaler.scale_
        z,_,x=features(raw,scaled)
        source=[rivals(x[2*i:2*i+80,i:i+40],z[2*i:2*i+80,i:i+40]) for i in range(0,240,40)]
        target=[]
        for d in halves[1-fold].values():
            z,_,x=features(*batch(d))
            target.append(rivals(x,z))
        wt=np.array([len(v[1]) for v in target])
        assert len(wt)==16 and wt.sum()==16*sum(len(d['lab'])//4 for k,d in
            halves[1-fold].items() if k[1]==0)
        arms={'global':lambda v:v[1]}
        for width in [15,30]:
            arms['original'+str(width)]=fit(source,[1/6]*6,width)
            arms['blend'+str(width)]=fit(source+target,[1/12]*6+list(.5*wt/wt.sum()),width)
        calx=[features(*batch(d)) for d in cal]
        panels={k:features(*batch(d)) for k,d in halves[fold].items()}
        for arm,predict in arms.items():
            def score(v):
                return combine(v[0],predict(v))[0]['scaled_score']
            blocks=list(map(score,calx))
            p=np.concatenate([s[m] for s,m,*_ in blocks])
            t=np.nextafter(np.sort(p)[-824],np.inf)
            h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in blocks),np.inf)
            assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
            for (cat,angle),panel in panels.items():
                s,m,c,right,probe=score(panel)
                accept=(s.max(2)>=t)&(c>=h)
                for scope,n in [('first',1),('all',len(s))]:
                    hits=accept[:n,:44]&right[:n]
                    err=accept[:n,44:]
                    row=dict(eligible=((s[:n,:44].max(2)>=t)&right[:n]).sum(),n=len(s),
                        correct=hits.sum(),known=hits.size,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                        rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),unknown=err.sum(),
                        absent=err.size,ever=len(set(probe[:n,44:][err])),false_pairs=(s[:n][m[:n]]>=t).sum(),
                        pairs=m[:n].sum())
                    r,=[r for r in prior if r['fold']==str(fold) and r['category']==cat
                        and r['start']==str(angle) and r['scope']==scope]
                    assert t==float(r['t']) and all(str(row[k])==r[k] for k in
                        ['rank','eligible','false_pairs','pairs','known','absent'])
                    if arm=='global':
                        assert t==float(r['t']) and h==float(r['h'])
                        assert all(str(v)==r[k] for k,v in row.items())
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,
                                     t=t,h=h,**row))
    assert len(rows)==320
    save(ROOT/'rival-offset.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
