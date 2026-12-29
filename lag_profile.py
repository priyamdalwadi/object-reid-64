"""Use CameraLab after band_grad, compare four vertical distances."""
from band_grad import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,encoder,rotate,ANGLES,fit,groups,pack,crop,cv2,Path,
    hashlib,ThreadPoolExecutor)
from collections import defaultdict
from record64 import compare

LAGS=(1,4,16,64)


def extract(r):
    path=Path('abo')/r['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    g,x,m=crop(cv2.imread(str(path)),regions=2)
    a=np.zeros((2,4),'u1')
    clipped=np.zeros_like(a)
    scale=max(10,g[m].std())
    for j,k in enumerate(LAGS):
        mask=m[k:]&m[:-k]
        if mask.sum()<8:
            continue
        u,v=g[k:][mask],g[:-k][mask]
        delta=abs(u-v)
        val=np.rint([254*(delta/np.maximum(20,(u+v)*.5)).mean(),100*delta.mean()/scale])
        clipped[:,j]=val>254
        a[:,j]=1+np.clip(val,0,254)
    return a,clipped,'wide' if g.shape[1]>g.shape[0] else 'tall_or_square'


def load():
    index={(r['spin'],int(r['degrees'])):r for name in
           ['quarter-known','quarter-absent','transfer-sample','opposite'] for r in table(name)}
    records=[index[k,j] for g in groups() for k in g for j in (0,90,180,270)]
    cats=np.repeat(['chair0','chair1','chair2','table','sofa','lamp'],488).tolist()
    records.extend(r for r in table('final-eligible') if r['role']!='ref')
    for r in table('azimuth-images'):
        deg=int(r['degrees'])
        if deg%90==45:
            records.append(dict(r,file="reserve/%s_%02d.jpg"%(r['spin'],deg//5)))
    assert len(records)==6024
    cats.extend(r['category'] for r in records[2928:])
    stats=defaultdict(lambda:np.zeros((4,4),int))
    fields=[]
    with ThreadPoolExecutor(6) as pool:
        for cat,r,(a,clip,aspect) in zip(cats,records,pool.map(extract,records)):
            fields.append(a.ravel())
            stats[cat,int(r['degrees']),aspect]+=np.vstack([np.ones(4,int),a[0]==0,clip])
    rows=[]
    for (cat,deg,aspect),items in stats.items():
        for k,(n,missing,local,contrast) in zip(LAGS,items.T):
            rows.append(dict(category=cat,degrees=deg,aspect=aspect,lag=k,n=n,missing=missing,
                             local_clip=local,contrast_clip=contrast))
    save(ROOT/'lag-support.csv',rows)
    ref=np.load(ROOT/'band-grad.npy')
    return np.column_stack([ref[:,0],ref[:,3],np.stack(fields)])


def distance(q,g):
    ok=(q[:,None]>0)&(g[None]>0)
    n=ok.sum(2)
    delta=np.log1p(abs(q[:,None].astype(float)-g[None]))
    avg=(delta*ok).sum(2)/np.maximum(n,1)
    d=np.sort(np.where(ok,delta,np.inf),axis=2)
    def stat(f):
        ix=np.rint(np.maximum(n-1,0)*f).astype(int)
        return np.take_along_axis(d,ix[:,:,None],axis=2)[:,:,0]
    return np.where(n[:,:,None]>0,np.dstack([avg,stat(.5),stat(.75)]),np.log(17)),n


def run(observer=None):
    cv2.setNumThreads(1)
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    fields=load()
    def attach(d,f):
        assert np.array_equal(d['lab'][:,3::4],f[:,:4])
        return dict(d,lab=np.hstack([d['lab'],f[:,4:]]))
    old=attach(read('opposite'),fields[:2928])
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    cal=[fetch(ix[40:80]) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=attach(read('azimuth'),fields[4476:])
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            d=attach(d,fields[2928+ix])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    def matrix(d,j):
        lab=d['lab'][:,:16].copy()
        source=np.frombuffer(pack(model,dict(d,lab=lab),2),'u1').reshape(-1,64)
        g=source.copy()
        q=subset(dict(d,lab=lab),slice(1,None,2))
        if j:
            values=d['lab'][:,12+4*j:16+4*j]
            faces=values[::2].reshape(-1,2,4)
            g[:,51::4]=np.rint(faces.sum(1)/np.maximum(1,(faces>0).sum(1))).astype('u1')
            q['lab'][:,3::4]=values[1::2]
        fixed=np.setdiff1d(np.arange(64),[51,55,59,63])
        blob=g.tobytes()
        assert len(blob)==64*len(g) and np.array_equal(source[:,fixed],g[:,fixed])
        x=compare(model,blob,q)[1]
        if j>=2:
            v,n=distance(q['lab'][:,3::4],np.frombuffer(blob,'u1').reshape(-1,64)[:,51::4])
            x[:,:,[5,9,13]]=v
            if (n==0).any():
                print('no overlap',int((n==0).sum()))
        return x
    rows=[]
    control={}
    for j,arm in enumerate(['base','relative','local','contrast']):
        x=matrix(train,j)
        scale=StandardScaler().fit(x.reshape(-1,15))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        blocks=[scores(design(matrix(d,j))@w,0) for d in cal]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for key,d in test.items():
            group,cat,angle=key
            z=design(matrix(d,j))@w
            if observer is not None:
                observer(arm,key,z,t,h)
            s,_,c,right,_=scores(z,0)
            eligible=(s[:,:44].max(2)>=t)&right
            hit=eligible&(c[:,:44]>=h)
            if not j:
                control[key]=hit
            for row in evaluate(z,t,h):
                if j<2:
                    prior,=[r for r in table('band-grad') if r['arm']==arm and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==float(prior['t']) and h==float(prior['h'])
                n=1 if row['scope']=='first' else len(hit)
                assert hit[:n].sum()==row['correct']
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,
                    eligible=eligible[:n].sum(),gained=(hit&~control[key])[:n].sum(),
                    lost=(~hit&control[key])[:n].sum(),**row))
        print(arm,t,h,flush=True)
    assert len(rows)==176
    save(ROOT/'lag-profile.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
