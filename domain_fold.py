"""Run from CameraLab after azimuth. All products here are development data."""
import hashlib
from pose_fold import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
                       scores,evaluate,threadpool_limits,encoder,rotate,ANGLES)
from richer_training import prepare,minimize,logsumexp,softmax,expit


def adapt(source,target):
    def loss(w):
        value=.5*w[:-1]@w[:-1]/480
        grad=w.copy()/480
        grad[-1]=0
        for j,(pos,neg) in enumerate([source]+target):
            good=pos@w
            logits=neg@w
            z=logsumexp(logits,axis=1)-np.log(neg.shape[1])
            a=.25/len(pos)/(len(target) if j else 1)
            value+=a*(np.logaddexp(0,-good).sum()+np.logaddexp(0,z).sum())
            g=softmax(logits,axis=1)*expit(z)[:,None]
            grad+=a*(neg.reshape(-1,len(w)).T@g.ravel()-pos.T@expit(-good))
        return value,grad
    center=np.linspace(-.1,.1,16)
    fd=np.array([(loss(center+d)[0]-loss(center-d)[0])/2e-6 for d in np.eye(16)*1e-6])
    diff=abs(fd-loss(center)[1]).max()
    res=minimize(loss,np.zeros(16),jac=True,method='L-BFGS-B',options=dict(ftol=1e-14,gtol=1e-9))
    grad=abs(res.jac).max()
    assert diff<1e-6 and res.success and grad<1e-5
    return res.x,dict(gradient=grad,diff=diff,iterations=res.nit)


def gates(cal,w):
    blocks=[scores(v@w,0) for v in cal]
    p=np.concatenate([s[m] for s,m,*_ in blocks])
    u=np.concatenate([z[:,44:].ravel() for _,_,z,_,_ in blocks])
    assert len(p)==len(cal)*24*44*23 and len(u)==len(cal)*24*4
    t=np.nextafter(np.sort(p)[-1-len(p)//500],np.inf)
    h=np.nextafter(u.max(),np.inf)
    assert (p>=t).sum()<=len(p)//500 and np.isfinite(h) and not (u>=h).any()
    return t,h


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    train=subset(read('opposite'),(4*order[:,:40].reshape(-1,1)+np.arange(4)).ravel())
    enc=encoder(train)
    x=enc(train)
    scale=StandardScaler().fit(x.reshape(-1,15))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    source=prepare(design(x),40)
    ref,=[r for r in table('pose-fold-fit') if r['fit']==r['cal']=='1']
    w0=np.array([float(ref['w'+str(i)]) for i in range(16)])
    t0,h0=float(ref['t']),float(ref['h'])
    ob=read('azimuth')
    records=table('azimuth-images')
    manifest=[r for r in records if int(r['degrees'])%90==45]
    prior=table('azimuth')
    data={}
    halves={}
    for i,cat,_,d,_ in datasets():
        if i<6:
            continue
        ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
        names=[manifest[j]['spin'] for j in ix[::4]]
        assert names==[r['spin'] for r in records if r['category']==cat and r['degrees']=='0']
        assert len(ix)==4*len(clean[cat])==len(d['lab'])==4*len(set(names))
        idx=sorted(range(len(names)),key=lambda j:hashlib.sha256(('domain-v1/'+names[j]).encode()).digest())
        halves[cat]=np.array_split(idx,2)
        for a in ANGLES:
            v=design(enc(rotate(subset(ob,ix) if a%90 else d,a)))
            for row in evaluate(v@w0,t0,h0):
                r,=[r for r in prior if r['category']==cat and int(r['start'])==a and r['scope']==row['scope']]
                assert all(str(val)==r[k] for k,val in row.items())
            data[cat,a]=v
    assert len(data)==16
    print('full counts verified',flush=True)
    rows,logs=[],[]
    for fold in range(2):
        tr,cal,test={},{},{}
        for cat,parts in halves.items():
            ev=parts[fold]
            ca,fit=np.split(parts[1-fold],[24])
            assert len(fit)>=9 and len(ev)>22
            assert np.array_equal(np.sort(np.r_[ca,fit,ev]),np.arange(len(clean[cat])))
            tr[cat],cal[cat]=[],[]
            for a in ANGLES:
                def take(ix):
                    q=(2*ix[:,None]+[0,1]).ravel()
                    return data[cat,a][q][:,ix]
                tr[cat].append(prepare(take(fit),len(fit)))
                cal[cat].append(take(ca))
                test[cat,a]=take(ev)
        def train_head(name,panels):
            w,diag=adapt(source,sum((tr[c] for c in panels),[]))
            logs.append(dict(fold=fold,category=name,ids=sum(len(tr[c][0][0])//2 for c in panels),
                         **diag,**{'w'+str(i):v for i,v in enumerate(w)}))
            return w
        pooled=train_head('pooled',list(tr))
        allcal=sum(cal.values(),[])
        shared=[('frozen',w0,(t0,h0)),('frozen_pool',w0,gates(allcal,w0)),
                ('pool_pool',pooled,gates(allcal,pooled))]
        for cat in tr:
            local=train_head(cat,[cat])
            arms=shared+[('frozen_cat',w0,gates(cal[cat],w0)),('pool_cat',pooled,gates(cal[cat],pooled)),
                         ('cat_cat',local,gates(cal[cat],local))]
            for a in ANGLES:
                for arm,w,(t,h) in arms:
                    z=test[cat,a]@w
                    s,_,c,right,_=scores(z,0)
                    raw=(s[:,:44].max(2)>=t)&right
                    hit=raw&(c[:,:44]>=h)
                    if arm=='frozen':
                        prev=hit
                    for row in evaluate(z,t,h):
                        n=1 if row['scope']=='first' else len(hit)
                        assert hit[:n].sum()==row['correct']
                        rows.append(dict(fold=fold,category=cat,start=a,arm=arm,t=t,h=h,
                           eligible=raw[:n].sum(),gained=(hit&~prev)[:n].sum(),lost=(~hit&prev)[:n].sum(),**row))
        print('fold',fold,'complete',flush=True)
    assert len(rows)==384 and len(logs)==10
    for arm,_,_ in arms:
        assert sum(r['known'] for r in rows if r['arm']==arm and r['scope']=='all')==68112
    save(ROOT/'domain-fold.csv',rows)
    save(ROOT/'domain-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
