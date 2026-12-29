"""Run in CameraLab after band_grad. Reuse the established ABO split."""
from band_grad import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,rotate,ANGLES,fit,groups,pack,crop,cv2,Path,
    hashlib,ThreadPoolExecutor)
from record64 import compare,normalize


def extract(r):
    path=Path('abo')/r['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    _,edge,m=crop(cv2.imread(str(path)),regions=2)
    codes=[]
    for idx in np.array_split(np.arange(len(m)),4):
        ok=m[idx]
        codes.append(1+np.clip(np.rint(edge[idx][ok].mean()*3*254/255),0,254) if ok.sum()>=8 else 0)
    x,y,w,h=cv2.boundingRect(m.astype('u1'))
    assert w*h>0
    fg=m[y:y+h,x:x+w]
    mass=fg.sum(1)
    span=np.where(mass>0,w-fg.argmax(1)-fg[:,::-1].argmax(1),0)
    assert np.all((mass<=span)&(span<=w))
    def profile(a):
        p=np.diff(np.interp(np.linspace(0,h,17),np.arange(h+1),np.r_[0,a.cumsum()]))*16/(h*w)
        assert np.isclose(p.mean(),a.mean()/w) and p.min()>=0 and p.max()<=1
        return p
    return np.r_[codes,profile(mass),profile(span),2*w<h]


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
    with ThreadPoolExecutor(6) as pool:
        return np.stack(list(pool.map(extract,records)))


def run():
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

    usage=[]
    def matrix(d,j):
        lab=d['lab'][:,:16].astype('u1')
        source=pack(model,dict(d,lab=lab),2)
        original=np.frombuffer(source,'u1').reshape(-1,64)
        q=subset(dict(d,lab=lab),slice(1,None,2))
        if j==0:
            return compare(model,source,q)[1]
        g=original.copy()
        g[:,24:32]=0
        profiles=d['lab'][:,16:48]
        if j>=2:
            p=profiles.reshape(-1,16,2).mean(2) if j==4 else profiles[:,16*(j-2):16*(j-1)]
            digits=np.rint(15*p[::2].reshape(-1,2,16).mean(1)).astype('u1')
            assert digits.max()<=15
            g[:,24:32]=digits[:,::2]*16+digits[:,1::2]
        blob=g.tobytes()
        assert len(blob)==64*len(g)
        decoded=np.frombuffer(blob,'u1').reshape(-1,64)
        assert np.array_equal(decoded[:,:24],original[:,:24])
        assert np.array_equal(decoded[:,32:],original[:,32:])
        def prefix(raw):
            buf=np.frombuffer(raw,'u1').reshape(-1,64).copy()
            buf[:,24:32]=0
            x=compare(model,buf.tobytes(),q)[1]
            bits=np.unpackbits(buf[:,:24],axis=1).astype(float)*2-1
            v=normalize(normalize(q['low']-model['low_mean'])@model['low_proj'][:,:192])
            x[:,:,0]=v.astype(float)@bits.T/np.sqrt(192)
            return x
        x=prefix(blob)
        if j==1:
            assert np.array_equal(x,prefix(source))
            return x
        a=decoded[:,24:32]
        recovered=np.stack([a//16,a%16],axis=2).reshape(-1,16)
        assert np.array_equal(recovered,digits)
        usage.append(dict(arm=j,n=recovered.size,zeros=(recovered==0).sum(),full=(recovered==15).sum()))
        delta=np.log1p(abs(15*p[1::2,None,:]-recovered[None]))
        return np.dstack([x,delta.mean(2),np.sort(delta,axis=2)[:,:,11]])

    rows=[]
    control={}
    for j,arm in [(1,'pad'),(0,'base'),(2,'mass'),(3,'span'),(4,'both')]:
        x=matrix(train,j)
        scale=StandardScaler().fit(x.reshape(-1,x.shape[2]))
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
            s,_,c,right,probe=scores(z,0)
            eligible=(s[:,:44].max(2)>=t)&right
            hit=eligible&(c[:,:44]>=h)
            err=(s[:,44:].max(2)>=t)&(c[:,44:]>=h)
            if j==1:
                control[key]=hit,err,right
            ref,bad,rank=control[key]
            narrow=d['lab'][1::2,-1].astype(bool)[2*probe[:,:44]+np.arange(44)%2]
            for row in evaluate(z,t,h):
                if j==0:
                    prior,=[r for r in table('band-grad') if r['arm']==arm and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==float(prior['t']) and h==float(prior['h'])
                n=1 if row['scope']=='first' else len(hit)
                assert hit[:n].sum()==row['correct']
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,
                    eligible=eligible[:n].sum(),gained=(hit&~ref)[:n].sum(),lost=(~hit&ref)[:n].sum(),
                    added=(err&~bad)[:n].sum(),removed=(~err&bad)[:n].sum(),
                    rank_gain=(right&~rank)[:n].sum(),rank_loss=(rank&~right)[:n].sum(),
                    narrow=narrow[:n].sum(),narrow_hits=(narrow&hit)[:n].sum(),**row))
        print(arm,t,h,flush=True)
    for j in [2,3,4]:
        print(j,{k:sum(r[k] for r in usage if r['arm']==j) for k in ['n','zeros','full']})
    assert len(rows)==220
    save(ROOT/'outline-code.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
