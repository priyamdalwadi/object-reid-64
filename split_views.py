"""Fixed-size opposing view representation for category-disjoint ABO development."""
from gallery_center import scores,split,read,subset,encoder,fit,np,StandardScaler,save,ROOT,threadpool_limits
from look_data import pack,compare,BASE,csv
from record64 import normalize


def split_encoder(train,arm):
    m=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    parts=[]
    for key,width in [('low',256),('sig',128)]:
        x=train[key]
        m[key+'_mean']=x.mean(0)
        p=np.random.default_rng(2026).normal(size=(x.shape[1],width)).astype('f')
        m[key+'_proj']=p
        for j in range(2):
            start=0 if arm.startswith('shared') else j*width//2
            parts.append((key,j,p[:,start:start+width//2]))

    def serialize(d,reverse):
        fields=[]
        for key,j,p in parts:
            view=d[key][2*(j^reverse)::4]
            fields.append(np.packbits(normalize(view-m[key+'_mean'])@p>=0,axis=1))
        lab=np.frombuffer(pack(m,d,2),np.uint8).reshape(-1,64)[:,48:]
        blob=np.hstack(fields+[lab]).tobytes()
        assert len(blob)==64*len(lab)
        return blob

    def decode(blob,q):
        g=np.frombuffer(blob,np.uint8).reshape(-1,64)
        cursor=0
        dots=[]
        for key,j,p in parts:
            size=p.shape[1]//8
            signs=np.unpackbits(g[:,cursor:cursor+size],axis=1).astype(float)*2-1
            cursor+=size
            v=normalize(normalize(q[key]-m[key+'_mean'])@p)
            dots.append(v.astype(float)@signs.T/np.sqrt(p.shape[1]))
        assert cursor==48
        # Only Lab columns of the original comparator are reused.
        lab=compare(m,blob,q)[1][:,:,2:]
        assert (lab[:,:,-1]>0).all()
        a,b,c,e=dots
        return np.dstack([(a+b)/2,(c+e)/2,lab,abs(a-b),abs(c-e)])

    def inputs(d,diagnose=False):
        q=subset(d,slice(1,None,2))
        x=decode(serialize(d,0),q)
        assert np.isfinite(x).all()
        if diagnose:
            y=decode(serialize(d,1),q)
            delta=abs(y-x)
            assert (delta[:,:,2:15]==0).all()
            if arm.startswith('shared'):
                assert not delta.any()
            same=np.arange(x.shape[0])[:,None]//2==np.arange(x.shape[1])
            stats=dict(swap_max=delta.max(),swap_mean=delta[:,:,:2].mean())
            for mask,label in [(same,'mate'),(~same,'other')]:
                for j,key in enumerate(['low','sig']):
                    stats[label+'_'+key]=x[mask,15+j].mean()
            return stats
        return x if arm.endswith('gap') else x[:,:,:15]
    return inputs


def experiment(arm,roles):
    order,families,digest=roles
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    data=read('opposite')
    def fetch(ix):
        return subset(data,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    rows=[]
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(families[keep,:80].ravel())&set(families[omit,80:].ravel())
        train=fetch(order[keep,:40])
        inputs=encoder(train) if arm=="pooled" else split_encoder(train,arm)
        x=inputs(train)
        scale=StandardScaler().fit(x.reshape(-1,x.shape[-1]))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'within',None)
        cal=[design(inputs(fetch(order[i,40:80])))@w for i in keep]
        test={i:design(inputs(fetch(order[i,80:])))@w for i in omit}
        diag={i:inputs(fetch(order[i,80:]),True) if arm!='pooled' else {} for i in omit}
        group=[scores(v,0) for v in cal]
        p=np.concatenate([s[m] for s,m,*_ in group])
        h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in group),np.inf)
        t=np.nextafter(np.sort(p)[-1-len(p)//500],np.inf)
        assert (p>=t).sum()<=len(p)//500 and np.isfinite(h)
        for i,z in test.items():
            s,m,c,right,probe=scores(z,0)
            accept=(s.max(2)>=t)&(c>=h)
            for scope,n in [('first',1),('all',42)]:
                hits=accept[:n,:44]&right[:n]
                err=accept[:n,44:]
                fp=(s[:n][m[:n]]>=t).sum()
                rows.append(dict(panel=i,arm=arm,ties=(~np.isfinite(c[:n])).sum(),scope=scope,t=t,h=h,correct=hits.sum(),
                     known=44*n,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                     rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),
                     unknown=err.sum(),absent=40*n,ever=len(set(probe[:n,44:][err])),
                     standalone=fp,pairs=m[:n].sum(),**diag[i]))
    assert len(rows)==12
    return rows


if __name__=='__main__':
    with threadpool_limits(1):
        roles=split()
        baseline=experiment('pooled',roles)
        ref=[r for r in csv.DictReader((BASE/'gallery-center.csv').open()) if r['k']=='0']
        assert len(ref)==12
        for a,b in zip(baseline,ref):
            assert all(str(a[key])==b[key] for key in a.keys()&b.keys())
        rows=[]
        for arm in ('shared','shared_gap','complement','complement_gap'):
            rows.extend(experiment(arm,roles))
        for r in baseline:
            rows.append({key:r.get(key,'') for key in rows[0]})
        save(ROOT/'split-views.csv',rows)
