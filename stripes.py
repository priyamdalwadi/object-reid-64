from native_transfer import (np,ROOT,save,threadpool_limits,read,subset,fit,masked,
                             gallery,result,gates,development_ids,MASK,frames,BASE,csv)
from physical_transfer import transform,enroll,compare,record,features
from turn_input import load,cv2


def extract(im,mask):
    y,x=np.nonzero(cv2.erode(mask,np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0))
    output={}
    if len(y):
        _,top,_,height=cv2.boundingRect(mask)
        row=(y+.5-top)/height
        lab=cv2.cvtColor(im,cv2.COLOR_BGR2Lab)[y,x]
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
        grad=np.hypot(cv2.Sobel(gray,-1,1,0)[y,x],cv2.Sobel(gray,-1,0,1)[y,x])/4
        vals=np.column_stack([lab,48*np.log1p(grad)])
    for n in [4,6,8]:
        d=4 if n==6 else 3
        out=np.full((n,d),np.nan)
        if len(y):
            for j in range(n):
                use=(n*row).astype(int)==j
                if use.sum()>=8:
                    out[j]=vals[use,:d].mean(0)
        output[n]=out
    return output


def code(x):
    return np.where(np.isfinite(x),1+np.rint(x.clip(0,254)),0).astype('u1')


def band_pair(v):
    a=v[::2].reshape(-1,2,*v.shape[1:])
    count=np.isfinite(a).sum(1)
    mu=np.where(count>0,np.nansum(a,1)/count.clip(1),np.nan)
    return code(mu),code(v[1::2])


def build(ref,source,idx,cache,maps=None,projections=None):
    a,_=transform(ref,subset(source,idx),4,.5)
    if maps is not None:
        for key,matrix in maps.items():
            for role in (0,1):
                mu=ref[key][role::2].mean(0)
                a[key][role::2]=(a[key][role::2]-mu)@matrix+mu
    p=cache['p'][idx].copy()
    v=cache['v'][idx]
    use=cache['valid'][idx]
    p[~use]=1
    valid=use.reshape(-1,4)[:,::2].all(1)
    m,blob,_=enroll(ref,subset(a,slice(0,None,2)),p[::2],projections)
    r=np.frombuffer(record(blob,v[::2],'combined'),'u1').reshape(-1,64).copy()
    r[~valid]=0
    return m,subset(a,slice(1,None,2)),p[1::2],v[1::2],use[1::2],r


def compare_panel(pack,bands,n,maximum,extra=None,widths=None):
    m,q,p,v,query_ok,base=pack
    r=base.copy()
    valid=r.any(1)
    if n==-1 or n==4:
        full=np.concatenate([r[:,32:48].reshape(-1,4,4),r[:,48:56].reshape(-1,4,2)],2)
        r[:,32:44]=full[:,[0,3]].reshape(-1,12)
        r[:,44:56]=0
    if n>0:
        e,b=band_pair(bands[n])
        start=44 if n==4 else 32
        r[:,start:56]=e.reshape(-1,56-start)
        r[~valid]=0
    if extra is not None:
        assert n==-1 and extra.shape==(len(r),12) and not r[:,44:56].any()
        r[valid,44:56]=extra[valid]
    coarse=m.get('breadth') in ('coarse','learned','nested')
    if coarse:
        from coarse_codec import encode_pair,decode_pair
        assert widths is not None and extra is not None and n==-1
        r[:,56:58]=encode_pair(r[:,56:58],widths,valid,m.get("levels"))
    elif widths is not None:
        from breadth_codec import compress,expand
        assert n==-1 and extra is not None
        r[:,32:44]=compress(r[:,32:44],widths,valid)
    blob=r.tobytes()
    assert len(blob)==64*len(r)
    decoded=np.frombuffer(blob,'u1').reshape(-1,64)
    assert np.array_equal(decoded,r)
    pad=decoded.copy()
    pad[:,56:]=0
    raw=compare(m,pad.tobytes(),q,p,'control')
    temp=decoded.copy()
    if coarse:
        temp[:,56:58]=128
    temp[~valid,56:58]=128
    x,_=features(raw,temp.tobytes(),v,'combined',1,0)
    if coarse:
        factors,shape=decode_pair(decoded[:,56:58],m.get("levels"))
        x[:,:,:2]=(raw[:,:,:2]/factors).clip(-1,1)
    keep=query_ok[:,None]&valid[None,:]
    if n==0:
        return x,keep
    terms=[x[:,:,:2],x[:,:,8:]]
    if n in [-1,4]:
        a=decoded[:,32:44].reshape(-1,2,6)
        if widths is not None and not coarse:
            photo,shape=expand(decoded[:,32:44])
            a=photo.reshape(-1,2,6)
        terms.append(np.log1p(abs(p[:,None,[0,3]].astype(float)-a[None]).mean(2)))
        if widths is not None:
            terms.append(np.log1p(abs(15*v[:,None,2:5]-shape[None])))
    if n>0:
        a=decoded[:,start:56].reshape(e.shape)
        common=(a[None,:,:,0]>0)&(b[:,None,:,0]>0)
        delta=abs(b[:,None].astype(float)-a[None])*common[:,:,:,None]
        keep&=common.any(2)
        terms.append(np.log1p(delta.sum(2)/common.sum(2).clip(1)[:,:,None]))
        if maximum:
            terms.append(np.log1p(delta.max(2)))
    if 'suffix_width' in m:
        from dual_score import split_scores
        prefix,suffix=split_scores(m,q,decoded)
        terms[0]=terms[0].copy()
        terms[0][:,:,0]=prefix
        if suffix is not None:
            terms.append(suffix)
    output=np.dstack(terms),keep
    if extra is not None:
        if m.get('palette_metric','').startswith(('views-','twins-')):
            return output,(decoded[:,44:56],decoded[:,60:64])
        return output,decoded[:,44:56]
    return output


def run(observer=None):
    cv2.setNumThreads(1)
    old=np.load(ROOT/'physical.npz')
    cache=dict(np.load(ROOT/'native-image.npz'))
    ids=cache['ids']
    assert np.array_equal(old['ids'],ids) and set(ids.ravel())==set(development_ids())
    images,masks=load(ids.ravel())
    stats=[extract(a,b) for a,b in zip(images.reshape(-1,144,192,3),masks.reshape(-1,144,192))]
    bands={n:np.stack([d[n] for d in stats]) for n in [4,6,8]}
    source=dict(read('turn-dev'),low=cache['low'],sig=cache['sig'])
    prior={(int(r['panel']),int(r['shift'])):r for r in csv.DictReader((BASE/'native-shifts.csv').open())
           if r['mode']=='rows'}
    data=[]
    summary=[]
    coverage=[]
    for i in range(3):
        panels=np.arange(420).reshape(3,140)
        test,train,cal=[panels[(i+j)%3] for j in range(3)]
        refs=train[old['valid'].reshape(-1,4)[train].all(1)][:12]
        train=np.setdiff1d(train,refs)
        ref=subset(source,frames(refs))
        store=[]
        for group in [train,cal,test]:
            ix=frames(group)
            store.append((build(ref,source,ix,cache),{n:v[ix] for n,v in bands.items()}))
        for n in [0,-1,4,6,8]:
            for maximum in ([False,True] if n>0 else [False]):
                mode={0:'global',-1:'short',4:'hybrid',6:'edge',8:'lab'}[n]+('_max' if maximum else '')
                tr,ca,ev=[compare_panel(a,b,n,maximum) for a,b in store]
                if n>0 and not maximum:
                    supported=np.isfinite(store[2][1][n][:,:,0])
                    coverage.append(dict(panel=i,bands=n,total=supported.size,valid=supported.sum(),
                                         empty=(~supported.any(1)).sum(),eligible=ev[1].sum(),pairs=ev[1].size))
                model=fit({'local':[tr]})
                t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
                assert min(t,h)>MASK
                s=masked(model,ev)
                if observer is not None:
                    observer(mode,i,masked(model,ca),s,t,h)
                for j in range(140):
                    a,b,size,u=gallery(s,j)
                    r=result([(a,b)],.5,t,h)
                    if mode=='global':
                        assert all(r[k]==int(prior[i,j][k]) for k in r)
                    left,right=np.sort(b,1)[:,-2:].T
                    ok=((right>left)&(right>=t)&(right+.5*(right-left)>=h)).reshape(-1,2)
                    assert ok.sum()==r['unknown']
                    data.append(dict(mode=mode,panel=i,shift=j,t=t,h=h,size=size,**r,
                                     invalid_known=int(sum(a[np.arange(44),np.arange(44)//2]==MASK)),
                                     invalid_absent=int(sum((b==MASK).all(1))),
                                     positive=ok[:,0].sum(),negative=ok[:,1].sum(),
                                     original_unknown=ok[np.arange(len(u)),u%2].sum()))
    for mode in dict.fromkeys(r['mode'] for r in data):
        for scope in ['first','all']:
            for group in [0,1,2,'pooled']:
                block=[r for r in data if r['mode']==mode and (scope=='all' or r['shift']==0)
                       and (group=='pooled' or r['panel']==group)]
                d=dict(mode=mode,scope=scope,panel=group,shifts=len(block),min_size=min(a['size'] for a in block),
                       max_size=max(a['size'] for a in block))
                for key in list(block[0])[6:]:
                    d[key]=sum(r[key] for r in block)
                summary.append(d)
                if group=='pooled':
                    print(mode,scope,[d[k] for k in ['correct','rank','unknown','false_pairs','invalid_known','invalid_absent']])
    for label,rows in [('summary',summary),('shifts',data),('coverage',coverage)]:
        save(ROOT/('stripes-'+label+'.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
