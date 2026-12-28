from studio_geometry import record,features,fits,score
from nuisance import (np,ROOT,save,threadpool_limits,datasets,profiles,transform,
                      enroll,compare,subset,simulate,report,verify)
from record64 import normalize
from hue import shifts


def branch(mode,key,original,square):
    if mode=='blend':
        return normalize(normalize(original)+normalize(square))
    if mode=='square' or mode==key:
        return square
    return original


def make(mode,ref,d,p,v,cache,i):
    r=ref.copy()
    images=d.copy()
    for k in ['low','sig']:
        b=cache[k+str(i)]
        assert len(b)==len(d[k])+48 and len(ref[k])==48
        r[k]=branch(mode,k,ref[k],b[-48:])
        images[k]=branch(mode,k,d[k],b[:-48])
    a,_=transform(r,images,4,.5)
    m,blob,pad=enroll(r,subset(a,slice(0,None,2)),p[::2])
    raw=compare(m,pad,subset(a,slice(1,None,2)),p[1::2],'control')
    rec=record(blob,v[::2,:6],'shape')
    x,n=features(raw,rec,v[1::2,:6],'shape',1,0)
    assert n==0 and len(rec)==64*x.shape[1]
    code=np.frombuffer(rec,'u1').reshape(-1,64)
    return x,np.hstack([code[:,32:56],code[:,58:]])


def groups(mode,i,c,s,t,h,aspect):
    tags=np.digitize(aspect,[1.5,3])
    counts=np.zeros((3,6),int)
    for g,u,a,b in shifts(s):
        z=np.vstack([a,b])
        left,right=np.sort(z,axis=1)[:,-2:].T
        ok=(right>left)&(right>=t)&(right+.5*(right-left)>=h)
        kg=tags[(g[:,None]*2+[0,1]).ravel()]
        ug=tags[2*u+u%2]
        truth=np.arange(44)//2
        positive=a.argmax(1)==truth
        negative=z>=t
        negative[np.arange(44),truth]=False
        for k in range(3):
            where=np.r_[kg,ug]==k
            counts[k]+=[sum(kg==k),sum(ok[:44]&positive&(kg==k)),sum(ug==k),
                        sum(ok[44:]&(ug==k)),where.sum()*22-sum(kg==k),negative[where].sum()]
    return [dict(mode=mode,panel=i,category=c,group=k,known=n,correct=a,absent=b,
                 unknown=u,pairs=p,false_pairs=f) for k,(n,a,b,u,p,f) in enumerate(counts)]


def run():
    cache=np.load(ROOT/'square-input.npz')
    geom=np.load(ROOT/'studio.npz')
    colors=np.load(ROOT/'signed.npz')
    bank=[(i,c,ref,d,profiles(z,colors['arr_'+str(i)]),geom['arr_'+str(i)]) for i,c,ref,d,z in datasets()]
    fixed={}
    summary=[]
    detail=[]
    strata=[]
    for mode in ['original','low','sig','square','blend']:
        panels=[]
        for i,c,ref,d,p,v in bank:
            x,aux=make(mode,ref,d,p,v,cache,i)
            if mode=='original':
                fixed[i]=aux,x[:,:,2:]
            assert np.array_equal(fixed[i][0],aux) and np.array_equal(fixed[i][1],x[:,:,2:])
            panels.append((i,c,x))
        rows=[]
        for i,c,head,t,h in fits(panels):
            s=score(panels[i][2],head)
            rr,_,_=simulate(s,i,c,t,h)
            part=groups(mode,i,c,s,t,h,cache['aspect'+str(i)][1:-48:2])
            for key in ['known','correct','unknown','absent','false_pairs','pairs']:
                assert sum(r[key] for r in rr)==sum(r[key] for r in part)
            strata.extend(part)
            rows.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
        out=report(rows)
        if mode=='original':
            verify(out,'shape_clean','studio-summary.csv')
        summary.extend(out)
        detail.extend(rows)
    for name,data in [('summary',summary),('shifts',detail),('strata',strata)]:
        save(ROOT/('square-'+name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
