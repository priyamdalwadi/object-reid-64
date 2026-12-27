from shape34 import FRESH,selected,ROOT,cv2,ORDER,ANGLES,aloi,features,group,banks,np,csv,report,boundary
from verify_common import decode

def geometry(im,mask):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    m=mask>0
    valid=(m&(gray>10)).any()
    if not valid: m=gray>10
    if not m.any(): return [0,.5,.5]
    r=np.where(m)[0]
    height=np.ptp(r)+1
    pos=(r-r.min()+.5)/height
    def center(w):
        return np.average(pos,weights=w) if w.any() else .5
    return [height if valid else 0,center(gray[m]),center(np.ptp(im[m],axis=1))]

def build(ids):
    masks=dict(selected(ROOT/'aloi_mask4.tar',ids))
    dest={i:np.empty((72,3)) for i in ids}
    for (i,j),img in selected(ROOT/'aloi_red4_view.tar',ids):
        dest[i][j]=geometry(img,masks.pop((i,j)))
    assert not masks
    return np.array([dest[i] for i in ids])

def packed(p,h,x):
    idx=(np.arange(72)[:,None]+[0,4,10,14])%72
    z=np.rint(np.sqrt(h[:,idx].mean(2))*63).astype('uint8')
    bits=((z[...,None]>>np.arange(6))&1).astype('uint8').reshape(len(h),72,96)
    height=x[:,idx,0]
    info=x[:,idx,1:]
    tail=info.mean(2) if info.shape[-1]==2 else np.concatenate([info.min(2),info.max(2)],-1)
    extra=np.concatenate([height.min(2)[...,None],height.max(2)[...,None],
                           np.rint(tail*255)],-1).astype('uint8')
    rec=np.concatenate([p,np.packbits(bits,-1),extra],-1)
    assert rec.dtype==np.uint8 and rec[0,0].nbytes==64
    return np.frombuffer(rec.tobytes(),np.uint8).reshape(len(h),72,64)

def components(ids,x,refs):
    a,b,h,blank,_=features(ids)
    h=h[:,:,0]
    q,p=aloi.encode(a,b)
    rec=packed(p,h,x)
    g=decode(rec[:,:,:48])
    codes=np.unpackbits(rec[:,:,48:60],axis=-1).reshape(len(h),72,16,6)@(2.**np.arange(6))
    z=codes/np.linalg.norm(codes,axis=-1,keepdims=True)
    extra=rec[:,:,60:].astype(float).transpose(1,0,2)[:,None]
    lo,hi=extra[...,0],extra[...,1]
    def near(a,c):
        return (a@c.reshape(-1,384).T).reshape(len(ids),72,len(c),12).max(-1).transpose(1,0,2)
    risks=[(near(q,decode(v)),near(g,u)) for u,v in refs]
    results=[]
    for d in ANGLES:
        def roll(a):
            return np.roll(a,-d//5,axis=1).transpose(1,0,2)
        sem=roll(q)@g.transpose(1,2,0)
        dot=roll(np.sqrt(h))@z.transpose(1,2,0)
        color=1-np.sqrt(np.maximum(0,1-dot))
        r=[np.minimum(np.roll(u,-d//5,axis=0)[:,:,None],v[:,None]).max(-1) for u,v in risks]
        score=.75*sem+.25*color-.3*((1-2/3)*r[0]+(2/3)*r[1])
        v=roll(x)[:,:,None]
        height=v[...,0]
        valid=(lo>0)&(height>0)
        dist=abs(height-np.clip(height,lo,hi))/np.maximum(1,(lo+hi)/2)
        reject=valid&((height<.85*lo-2)|(height>1.15*hi+2))
        centroid=abs(v[...,1:]-extra[...,2:]/255).mean(-1)
        if x.shape[2]==2:
            a=v[...,1]
            centroid=abs(a-np.clip(a,extra[...,2]/255,extra[...,3]/255))*valid
        assert np.isfinite(score).all()
        score[np.roll(blank,-d//5,axis=1).T]=-np.inf
        results.append([score,dist*valid,reject,centroid])
    return np.stack(results,1)

def adjust(data,kind,k,tol,c):
    base,dist,reject,centroid=data
    s=base-c*centroid
    if kind=='gate':
        return np.where(reject,-np.inf,s)
    return s-k*np.maximum(0,dist-tol)

def run():
    ids=ORDER+FRESH
    path=ROOT/'height35.npy'
    if not path.exists():np.save(path,build(ids))
    x=np.load(path)
    refs=banks(True)
    train=x[:60,:,0]
    v=train[:,(np.arange(72)[:,None]+[0,4,10,14])%72]
    lo,hi=v.min(2),v.max(2)
    y=np.roll(train,-32,axis=1)
    tol=np.quantile((abs(y-np.clip(y,lo,hi))/np.maximum(1,(lo+hi)/2))[(lo>0)&(y>0)],.99)
    data=np.stack([components(ids[i:i+20],x[i:i+20],refs) for i in range(60,220,20)],1)
    with open('height35.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['kind','penalty','tolerance','centroid','limit','threshold','mean','minimum','wrong','far','pass'])
        for kind,k,t in [('base',0,0),('gate',0,0)]+[('soft',k,t) for k in [.5,1] for t in [.05,tol]]:
            for c in [0,.25]:
                s=adjust(data,kind,k,t,c)
                rates=[.009,.005]
                cuts=[boundary(s[:2],r,False) for r in rates]
                for rate,cut,row in zip(rates,cuts,report(s[2:],cuts)):
                    w.writerow([kind,k,t,c,rate,cut,*row])
                    print(kind,k,round(t,3),c,rate,np.round(row[:4],4),row[-1],flush=True)

if __name__=='__main__':
    with aloi.threadpool_limits(1):run()
