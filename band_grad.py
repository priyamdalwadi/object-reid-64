"""Four replacements for horizontal gradient bytes in the same development protocol."""
from cue_ablation import (split,coverage,table,read,subset,datasets,np,save,ROOT,
                       StandardScaler,scores,evaluate,threadpool_limits,encoder,rotate,ANGLES,fit,GROUPS)
from look_data import groups,pack
from quarter_extract import crop,cv2,Path,hashlib
from concurrent.futures import ThreadPoolExecutor

ARMS=['base','edge','vertical','magnitude','relative','scale']


def extract(r):
    path=Path('abo')/r['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    gray,x,m=crop(cv2.imread(str(path)),regions=2)
    assert not (m[:2].any() or m[-2:].any() or m[:,:2].any() or m[:,-2:].any())
    y=abs(cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3))/4
    magnitude=np.hypot(x,y)/np.float32(np.sqrt(2))
    relative=y>.1*np.maximum(gray,20)
    offsets=np.mean([abs(gray-np.roll(gray,i,axis=0)) for i in (-2,-1,1,2)],axis=0)
    out=np.zeros((5,4),'u1')
    for j,idx in enumerate(np.array_split(np.arange(len(m)),4)):
        ok=m[idx]
        if ok.sum()>=8:
            for k,v in enumerate([x,y,magnitude,relative,offsets]):
                value=v[idx][ok].mean()*(255 if k==3 else 3)
                out[k,j]=1+np.clip(np.rint(value*254/255),0,254)
    return out


def manifest():
    index={(r['spin'],int(r['degrees'])):r for name in
           ['quarter-known','quarter-absent','transfer-sample','opposite'] for r in table(name)}
    records=[index[k,j] for g in groups() for k in g for j in (0,90,180,270)]
    records.extend(r for r in table('final-eligible') if r['role']!='ref')
    for r in table('azimuth-images'):
        deg=int(r['degrees'])
        if deg%90==45:
            records.append(dict(r,file="reserve/%s_%02d.jpg"%(r['spin'],deg//5)))
    assert len(records)==6024
    return records


def load():
    records=manifest()
    with ThreadPoolExecutor(6) as pool:
        fields=np.stack(list(pool.map(extract,records)))
    assert np.array_equal(fields==0,np.broadcast_to(fields[:,:1]==0,fields.shape))
    print('missing, saturated',int((fields[:,0]==0).sum()),(fields==255).sum((0,2)),flush=True)
    np.save(ROOT/'band-grad.npy',fields)
    return fields


def attach(d,fields):
    assert np.array_equal(d['lab'][:,3::4],fields[:,0])
    return dict(d,lab=np.hstack([d['lab'],fields[:,1:].reshape(len(fields),16)]))


def run():
    cv2.setNumThreads(1)
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    fields=load()
    old=attach(read('opposite'),fields[:2928])
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    base=encoder(train)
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
    assert sorted(sum(GROUPS.values(),[]))==list(range(15))
    ids=[r['spin'] for r in manifest if r['category']=='PILLOW' and r['degrees']=='45']
    published={(r['spin'],int(r['start'])):r for r in table('azimuth-ids') if r['category']=='PILLOW'}
    never=np.array([sum(int(published[k,s][key]) for s in ANGLES for key in ['plus','minus'])==0 for k in ids])
    assert len(ids)==121 and never.sum()==67
    model={}
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    rows,paired,changes=[],[],[]
    control={}
    def matrix(d,j):
        lab=d['lab'][:,:16].copy()
        source=np.frombuffer(pack(model,dict(d,lab=lab),2),'u1').reshape(-1,64)
        if j>=2:
            lab[:,3::4]=d['lab'][:,16+4*(j-2):20+4*(j-2)]
        altered=dict(d,lab=lab)
        packed=np.frombuffer(pack(model,altered,2),'u1').reshape(-1,64)
        fixed=np.setdiff1d(np.arange(64),[51,55,59,63])
        assert np.array_equal(source[:,fixed],packed[:,fixed])
        return base(altered)
    for j,arm in enumerate(ARMS):
        x=matrix(train,j)
        calibration=[matrix(d,j) for d in cal]
        panels={k:matrix(d,j) for k,d in test.items()}
        drop=GROUPS['edge'] if arm=='edge' else []
        keep=np.setdiff1d(np.arange(15),drop)
        cols=slice(None) if arm!='edge' else keep
        scale=StandardScaler().fit(x[:,:,cols].reshape(-1,len(keep)))
        def design(v):
            return np.dstack([(v[:,:,cols]-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        blocks=[scores(design(v)@w,0) for v in calibration]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        known=[]
        for (group,cat,angle),v in panels.items():
            mat=design(v)
            z=mat@w
            for row in evaluate(z,t,h):
                if arm in ['base','edge']:
                    prior,=[r for r in table('cue-ablation') if r['drop']==arm and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==float(prior['t']) and h==float(prior['h'])
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
            if cat!='PILLOW':
                continue
            s,mask,c,right,probe=scores(z,0)
            accept=(s.max(2)>=t)&(c>=h)
            hit=accept[:,:44]&right
            err=accept[:,44:]
            def count(a):
                return np.bincount((probe[:,:44] if a.shape[1]==44 else probe[:,44:])[a],minlength=len(ids))
            hits=count(hit)
            known.append(hits)
            if arm=='base':
                control[angle]=hit,err
                for i,k in enumerate(ids):
                    r=published[k,angle]
                    assert hits[i]==int(r['plus'])+int(r['minus']) and count(err)[i]==int(r['unknown'])
            prev,bad=control[angle]
            delta=[count(x) for x in [hit&~prev,prev&~hit,err&~bad,bad&~err]]
            for i,k in enumerate(ids):
                paired.append(dict(arm=arm,start=angle,spin=k,never=int(never[i]),hits=hits[i],
                    gained=delta[0][i],lost=delta[1][i],added=delta[2][i],removed=delta[3][i]))
        a=np.stack(known)>0
        changes.append(dict(arm=arm,rescue=(never&a.any(0)).sum(),every=(never&a.all(0)).sum(),
                            lost=(~never&~a.any(0)).sum()))
    assert len(rows)==264 and len(paired)==2904
    for name,data in [('band-grad',rows),('band-grad-paired',paired),('band-grad-changes',changes)]:
        save(ROOT/(name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
