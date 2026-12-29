"""From CameraLab after band_grad."""
from band_grad import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,encoder,rotate,ANGLES,fit,groups,pack,crop,cv2,Path,
    hashlib,ThreadPoolExecutor)
from collections import defaultdict
from record64 import compare

from record64 import normalize


from kiss_metric import metric

AXES=normalize(np.array([[1,0,0],[0,1,0],[0,0,1],[0,1,1],[0,1,-1],[1,1,0],[1,0,1],[1,-1,-1]],float))
BASIS=normalize(np.array([[1,1,1],[1,-1,0],[1,1,-2]],float))
assert np.allclose(BASIS@BASIS.T,np.eye(3))


def encode_sd(x):
    z=x-x.mean(0)
    variance=np.diag(AXES@(z.T@z/len(z))@AXES.T)
    return np.rint(48*np.log1p(np.sqrt(np.maximum(variance,0))))


def extract(r):
    path=Path('abo')/r['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    im=cv2.imread(str(path))
    lab,_,m=crop(im,regions=True)
    rgb,_,profile,_=crop(im)
    h,w=m.shape
    y,x=(448-h)//2,(448-w)//2
    pixels=rgb[y:y+h,x:x+w][m]
    if len(pixels)<8:
        return profile[3::4],np.zeros(16,'u1'),0,0
    log=50*np.log(10.+pixels.astype(float))@BASIS.T
    raw=np.concatenate([encode_sd(lab[m].astype(float)),encode_sd(log)])
    return profile[3::4],(1+raw.clip(0,254)).astype('u1'),int((raw[:8]>254).sum()),int((raw[8:]>254).sum())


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
    toy=np.arange(51).reshape(17,3)**2%127
    assert np.array_equal(encode_sd(toy),np.rint(48*np.log1p((toy@AXES.T).std(0))))
    stats=defaultdict(lambda:np.zeros(4,int))
    fields=[]
    with ThreadPoolExecutor(5) as pool:
        for cat,r,(edge,a,c1,c2) in zip(cats,records,pool.map(extract,records)):
            fields.append(np.r_[edge,a])
            stats[cat,int(r['degrees'])]+=[1,int((a==0).any()),c1,c2]
    save(ROOT/'dispersion-support.csv',[dict(category=k,angle=j,n=n,missing=m,lab_clip=c1,log_clip=c2)
                                      for (k,j),(n,m,c1,c2) in stats.items()])
    fields=np.stack(fields)
    assert np.array_equal(fields[:,:4],np.load(ROOT/'band-grad.npy')[:,0])
    return fields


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
    refs=[]
    for i,cat,ref,d,_ in datasets():
        if i>=6:
            refs.append(ref)
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            d=attach(d,fields[2928+ix])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        p=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
        views=list(np.split(train[key],6))+[r[key] for r in refs]
        assert len(views)==10 and sum(map(len,views))==1152
        lam,u,_=metric([normalize((v-model[key+'_mean']).astype(float)) for v in views])
        model[key+'_proj']=(((u*np.sqrt(lam))@u.T)@p).astype('f')
    def matrix(d,j):
        lab=d['lab'][:,:16].copy()
        source=np.frombuffer(pack(model,dict(d,lab=lab),2),'u1').reshape(-1,64)
        g=source.copy()
        q=subset(dict(d,lab=lab),slice(1,None,2))
        g[:,24:32]=0
        if j==0:
            return compare(model,source.tobytes(),q)[1]
        fields=d['lab'][:,24:32] if j==3 else d['lab'][:,16:24]
        assert fields.shape==(len(lab),8) and fields.dtype==np.uint8
        if j>=2:
            faces=fields[::2].reshape(-1,2,8)
            g[:,24:32]=np.rint(faces.sum(1)/np.maximum(1,(faces>0).sum(1))).astype('u1')
        blob=g.tobytes()
        buf=np.frombuffer(blob,'u1').reshape(-1,64)
        assert len(blob)==64*len(source)
        assert np.array_equal(buf[:,:24],source[:,:24]) and np.array_equal(buf[:,32:],source[:,32:])
        x=compare(model,blob,q)[1]
        bits=np.unpackbits(buf[:,:24],axis=1).astype(float)*2-1
        v=normalize(normalize(q['low']-model['low_mean'])@model['low_proj'][:,:192])
        x[:,:,0]=v.astype(float)@bits.T/np.sqrt(192)
        if j==1:
            return x
        def decode(a):
            a=a.astype(float)
            return a
        a,b=decode(fields[1::2])[:,None],decode(buf[:,24:32])[None]
        extra=np.where((a>0)&(b>0),np.log1p(abs(a-b)),np.log(17))
        return np.dstack([x,extra])

    rows=[]
    control={}
    for j,arm in enumerate(['assisted_full','pad','lab','log']):
        x=matrix(train,j)
        scale=StandardScaler().fit(x.reshape(-1,x.shape[-1]))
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
                if j==0:
                    prior,=[r for r in table('kiss-metric') if r['arm']==arm and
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
    save(ROOT/'dispersion.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
