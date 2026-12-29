"""From CameraLab after band_grad."""
from band_grad import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,encoder,rotate,ANGLES,fit,groups,pack,crop,cv2,Path,
    hashlib,ThreadPoolExecutor)
from collections import defaultdict
from record64 import compare

from record64 import normalize


def energy(g,m):
    x=np.log(20.+g.astype(float))
    values=[]
    for axis in (1,0):
        last=x[m]
        for k in (1,2,4,8):
            kernel=cv2.getGaussianKernel(6*k+1,k)
            if axis==1:
                kernel=kernel.T
            def blur(a):
                return cv2.filter2D(a,-1,kernel,borderType=cv2.BORDER_CONSTANT)[m]
            count=blur(m.astype(float))
            assert count.min()>1e-8
            new=blur(x*m)/count
            values.append(abs(last-new).mean())
            last=new
    return np.array(values)


def extract(r):
    path=Path('abo')/r['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    g,_,m=crop(cv2.imread(str(path)),regions=2)
    pixels=m.sum()
    thin=pixels<1000 or min(g.shape)<32 or m.mean()<.1
    if pixels<8:
        return np.zeros(8,'u1'),0,thin
    raw=np.rint(50*np.log1p(100*energy(g,m)))
    return (1+np.clip(raw,0,254)).astype('u1'),int((raw>254).sum()),thin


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
    mask=np.eye(60,dtype=bool)
    mask[12:25,15:30]=True
    assert energy(75.*mask,mask).max()<1e-10
    stats=defaultdict(lambda:np.zeros(4,int))
    fields=[]
    with ThreadPoolExecutor(6) as pool:
        for cat,(a,clip,thin) in zip(cats,pool.map(extract,records)):
            fields.append(a)
            stats[cat]+=[1,int(thin),int((a==0).any()),clip]
    save(ROOT/'octave-support.csv',[dict(category=k,n=n,thin=t,missing=m,clip=c)
                                   for k,(n,t,m,c) in stats.items()])
    ref=np.load(ROOT/'band-grad.npy')
    return np.column_stack([ref[:,0],np.stack(fields)])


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
        g[:,24:32]=0
        if j==0:
            return compare(model,source.tobytes(),q)[1]
        fields=d['lab'][:,16:]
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
            return a if j==2 else a.reshape(-1,2,4).mean(1)
        a,b=decode(fields[1::2])[:,None],decode(buf[:,24:32])[None]
        extra=np.where((a>0)&(b>0),np.log1p(abs(a-b)),np.log(17))
        return np.dstack([x,extra])

    rows=[]
    control={}
    for j,arm in enumerate(['base','pad','direction','pooled']):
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
    save(ROOT/'octave.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
