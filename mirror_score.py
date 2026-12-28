from square_score import (np,ROOT,save,threadpool_limits,datasets,profiles,
                          transform,enroll,compare,subset,record,features,
                          normalize,shifts,simulate,report,verify,fits,score)


def make(mode,i,ref,d,p,v,cache):
    r=ref.copy()
    images=d.copy()
    alt=d.copy()
    for k in ['low','sig']:
        b=cache[k+str(i)]
        assert len(b)==len(d[k])+48
        alt[k]=b[:-48]
        if mode in [k,'both']:
            r[k]=normalize(normalize(ref[k])+normalize(b[-48:]))
            images[k]=normalize(normalize(d[k])+normalize(b[:-48]))
    a,_=transform(r,images,4,.5)
    m,blob,pad=enroll(r,subset(a,slice(0,None,2)),p[::2])
    rec=record(blob,v[::2,:6],'shape')

    def read_query(data):
        raw=compare(m,pad,subset(data,slice(1,None,2)),p[1::2],'control')
        x,n=features(raw,rec,v[1::2,:6],'shape',1,0)
        assert n==0 and len(rec)==64*x.shape[1]
        return x
    x=read_query(a)
    if mode=='change':
        mirror=read_query(transform(r,alt,4,.5)[0])
        x=np.dstack([x,abs(x[:,:,:2]-mirror[:,:,:2])])
    return x,np.frombuffer(rec,'u1').reshape(-1,64)


def direction(mode,i,c,s,t,h,previous):
    out=np.zeros((2,10),int)
    for j,(g,u,a,b) in enumerate(shifts(s)):
        z=np.vstack([a,b])
        left,right=np.sort(z,axis=1)[:,-2:].T
        ok=(right>left)&(right>=t)&(right+.5*(right-left)>=h)
        truth=np.arange(44)//2
        ok[:44]&=a.argmax(1)==truth
        wrong=z>=t
        wrong[np.arange(44),truth]=False
        if mode=='original':
            previous[i,j]=ok.copy()
        old=previous[i,j]
        for k in range(2):
            known=np.arange(44)%2==k
            unknown=u%2==k
            sel=np.r_[known,unknown]
            gain=ok&~old
            loss=old&~ok
            out[k]+=[known.sum(),ok[:44][known].sum(),unknown.sum(),ok[44:][unknown].sum(),
                     sel.sum()*22-known.sum(),wrong[sel].sum(),gain[:44][known].sum(),
                     loss[:44][known].sum(),gain[44:][unknown].sum(),loss[44:][unknown].sum()]
    keys='known correct absent unknown pairs false_pairs recovered lost added prevented'.split()
    return [dict(mode=mode,panel=i,category=c,angle=90+180*j,**dict(zip(keys,v))) for j,v in enumerate(out)]


def run():
    cache=np.load(ROOT/'mirror-input.npz')
    geom=np.load(ROOT/'studio.npz')
    colors=np.load(ROOT/'signed.npz')
    bank=[(i,c,ref,d,profiles(z,colors['arr_'+str(i)]),geom['arr_'+str(i)]) for i,c,ref,d,z in datasets()]
    fixed={}
    previous={}
    data=[]
    summary=[]
    angles=[]
    for mode in ['original','low','sig','both','change']:
        panels=[]
        for i,c,ref,d,p,v in bank:
            x,code=make(mode,i,ref,d,p,v,cache)
            if mode=='original':
                fixed[i]=code,x
            cols=np.r_[32:56,58:64]
            assert np.array_equal(fixed[i][0][:,cols],code[:,cols])
            assert np.array_equal(fixed[i][1][:,:,2:],x[:,:,2:9])
            if mode=='change':
                assert np.array_equal(fixed[i][0],code) and np.array_equal(fixed[i][1],x[:,:,:9])
            panels.append((i,c,x))
        rows=[]
        for i,c,head,t,h in fits(panels):
            s=score(panels[i][2],head)
            rr,_,_=simulate(s,i,c,t,h)
            part=direction(mode,i,c,s,t,h,previous)
            for key in ['known','correct','unknown','absent','false_pairs','pairs']:
                assert sum(r[key] for r in rr)==sum(r[key] for r in part)
            angles.extend(part)
            rows.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
        out=report(rows)
        if mode=='original':
            verify(out,'shape_clean','studio-summary.csv')
        summary.extend(out)
        data.extend(rows)
    for name,values in [('summary',summary),('shifts',data),('directions',angles)]:
        save(ROOT/('mirror-'+name+'.csv'),values)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
