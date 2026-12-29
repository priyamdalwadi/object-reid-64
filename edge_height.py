"""Run in CameraLab after band_grad. Reuse the established ABO split."""
from band_grad import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,rotate,ANGLES,fit,groups,pack,crop,cv2,Path,
    hashlib,ThreadPoolExecutor)
from record64 import compare,normalize


def extract(r):
    path=Path('abo')/r['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    im=cv2.imread(str(path))
    rgb,_,profile,fallback=crop(im)
    mask=cv2.morphologyEx((im.min(2)<235).astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    keep=stats[:,4]>max(8,mask.size*.0005)
    keep[0]=False
    mask=keep[labels].astype('u1')
    assert fallback==(mask.mean()<.015)
    if fallback:
        mask[:]=1
    _,_,w,h=cv2.boundingRect(mask)
    height=max(1,round(h*(420/max(w,h))))
    top=(448-height)//2
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    mass=abs(cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)).sum(1,dtype=float).cumsum()
    levels=(np.arange(6)+.5)/6
    u=(np.searchsorted(mass,mass[-1]*levels)+.5-top)/height if mass[-1]>0 else levels
    aspect=np.log2(w/h)
    return np.r_[profile[3::4],np.clip(u,0,1),(np.clip(aspect,-3,3)+3)/6,
                 mass[-1]==0,abs(aspect)>3,((u<0)|(u>1)).sum(),2*w<h]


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

    print('zero, aspect clips, height clips, narrow',fields[:,-4:].sum(0),flush=True)
    rivals=[('5de983cf','3b5c1332'),('0b5fa9be','e61700d3'),('9406fe19','e00d8a3c')]
    selected=rivals+[(b,a) for a,b in rivals]
    pair_rows=[]
    def matrix(d,j):
        lab=d['lab'][:,:16].astype('u1')
        source=pack(model,dict(d,lab=lab),2)
        original=np.frombuffer(source,'u1').reshape(-1,64)
        q=subset(dict(d,lab=lab),slice(1,None,2))
        if j==0:
            return compare(model,source,q)[1]
        g=original.copy()
        g[:,24:32]=0
        if j>=2:
            p=d['lab'][:,16:23]
            vals=p[::2].reshape(-1,2,7).mean(1)
            sig=normalize(d['sig'][::2]).reshape(-1,2,768)
            cos=(sig[:,0]*sig[:,1]).sum(1).astype(float)
            raw=np.column_stack([vals,(np.clip(cos,-1,1)+1)/2])
            width=min(8,4+j)
            g[:,24:24+width]=np.rint(255*raw[:,:width]).astype('u1')
            assert not g[:,24+width:32].any()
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
        a=decoded[:,24:32].astype(float)
        assert (abs(a[:,:width]-255*raw[:,:width])<=.50000001).all()
        diff=abs(255*p[1::2,None,:]-a[None,:,:7])
        extra=[np.log1p(diff[:,:,:6].mean(2)),np.log1p(diff[:,:,:6].max(2))]
        if j>=3:
            extra.append(np.log1p(diff[:,:,6]))
        if j>=4:
            sim=np.broadcast_to(a[:,7]/127.5-1,x.shape[:2])
            if j==5:
                extra.extend([term*np.maximum(sim,0) for term in extra])
            extra.append(sim)
        return np.dstack([x,*extra])

    rows=[]
    control={}
    for j,arm in [(1,'pad'),(0,'base'),(2,'height'),(3,'aspect'),(4,'cosine'),(5,'interaction')]:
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
            if group=='extra':
                names=[r['spin'] for r in manifest if r['category']==cat and r['degrees']=='45']
                shifts,cols=np.where(err)
                source=probe[shifts,44+cols]
                dest=(shifts+s[shifts,44+cols].argmax(1))%len(names)
                for a,b in selected:
                    if a in names:
                        cnt=((source==names.index(a))&(dest==names.index(b))).sum()
                        pair_rows.append(dict(arm=arm,category=cat,start=angle,source=a,winner=b,accepted=cnt))
            for row in evaluate(z,t,h):
                if j<2:
                    prior,=[r for r in table('outline-code') if r['arm']==arm and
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
    assert len(rows)==264 and len(pair_rows)==144
    for a,b in selected:
        total=sum(r['accepted'] for r in pair_rows if r['arm']=='base' and r['source']==a and r['winner']==b)
        old,=[r for r in table('spin-pairs') if r['source']==a and r['winner']==b]
        assert total==int(old['accepted'])
    save(ROOT/'edge-height.csv',rows)
    save(ROOT/'edge-pairs.csv',pair_rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
