from validate32 import FRESH,T
from rgb30 import selected,ROOT,cv2
from score30 import ORDER,ANGLES,aloi,features,group,banks,np,csv
from mix31 import mix,report,boundary

def shape(im,mask):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    m=mask>0
    if not (m&(gray>10)).any():
        m=gray>10 if gray.max()>10 else np.ones_like(m)
    r,c=np.where(m)
    part=np.where(m,gray,0)[r.min():r.max()+1,c.min():c.max()+1]
    h,w=part.shape
    n=max(h,w)
    a,b=(n-h)//2,(n-w)//2
    square=np.zeros((n,n),np.uint8)
    square[a:a+h,b:b+w]=part
    v=cv2.resize(square,(128,128),interpolation=cv2.INTER_LINEAR)>10
    if not v.any(): return np.zeros(13)
    r,c=np.where(v)
    h,w=np.ptp(r)+1,np.ptp(c)+1
    widths=v.sum(1)[r.min():r.max()+1]
    aspect=(np.clip(np.log2(w/h),-2,2)+2)/4
    means=lambda k:[band.mean() if len(band) else 0 for band in np.array_split(widths,k)]
    return np.r_[aspect,widths.mean()/w,np.array(means(2))/w,
                 (r.mean()-r.min()+.5)/h,np.array(means(8))/widths.max()]

def build(ids):
    masks=dict(selected(ROOT/'aloi_mask4.tar',ids))
    dest={i:np.empty((72,13)) for i in ids}
    for (i,j),img in selected(ROOT/'aloi_red4_view.tar',ids):
        dest[i][j]=shape(img,masks.pop((i,j)))
    assert not masks
    return np.array([dest[i] for i in ids])

def aux(h,x,mode):
    idx=(np.arange(72)[:,None]+[0,4,10,14])%72
    k=4 if mode=='width' else 6
    levels=(1<<k)-1
    z=np.rint(np.sqrt(h[:,idx].mean(2))*levels).astype('uint8')
    bits=((z[...,None]>>np.arange(k))&1).astype('uint8').reshape(len(h),72,-1)
    v=x[:,idx]
    if mode=='width': g=v[...,5:].mean(2)
    elif mode=='profile': g=v[...,:4].mean(2)
    else:
        g=np.stack([v[...,0].min(2),v[...,0].max(2),v[...,1].mean(2),v[...,4].mean(2)],-1)
    record=np.concatenate([np.packbits(bits,-1),np.rint(g*255).astype('uint8')],-1)
    assert record[0,0].nbytes==16
    codes=np.unpackbits(record[:,:,:2*k],axis=-1).reshape(len(h),72,16,k)@(2.**np.arange(k))
    return codes/np.linalg.norm(codes,axis=-1,keepdims=True),record[:,:,2*k:]/255

def distances(h,x,mode):
    z,g=aux(h,x,mode)
    for d in ANGLES:
        def roll(v):
            return np.roll(v,-d//5,axis=1).transpose(1,0,2)
        dot=roll(np.sqrt(h))@z.transpose(1,2,0)
        color=(1-np.sqrt(np.maximum(0,1-dot))).astype('f')
        a=roll(x)[:,:,None]
        b=g.transpose(1,0,2)[:,None]
        if mode=='width': err=abs(a[...,5:]-b).mean(-1)
        elif mode=='profile': err=abs(a[...,:4]-b).mean(-1)
        else:
            err=abs(a[...,0]-np.clip(a[...,0],b[...,0],b[...,1]))
            if mode=='interval': err=(err+abs(a[...,1]-b[...,2])+abs(a[...,4]-b[...,3]))/3
        yield color,err

def run():
    ids=ORDER+FRESH
    path=ROOT/'shape34.npy'
    if not path.exists(): np.save(path,build(ids))
    x=np.load(path)
    refs=banks(True)
    data=np.stack([group(ids[i:i+20],refs) for i in range(60,220,20)],1)
    risk=.3*((1-2/3)*data[1]+(2/3)*data[2])
    h=features(ids)[2][:,:,0]
    with open('shape34.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mode','weight','threshold','tolerance','mean','minimum','wrong','far','pass'])
        def check(mode,weight,s,tol=0,cut=None):
            s=s.astype(float)
            t=boundary(s[:2],.009,False) if cut is None else cut
            row=next(report(s[2:],[t]))
            w.writerow([mode,weight,t,tol,*row])
            print(mode,weight,np.round(row[:4],4),row[4],flush=True)
        check('base',0,mix(data,2/3,3),cut=T)
        for mode in ['profile','interval','aspect','width']:
            train=list(distances(h[:60],x[:60],mode))[9][1]
            tol=np.quantile(np.diagonal(train,axis1=1,axis2=2),.9)
            color,err=np.stack([np.stack(list(distances(h[i:i+20],x[i:i+20],mode)),1)
                                for i in range(60,220,20)],1)
            base=.75*data[0]+.25*color-risk
            check(mode,0,base)
            check(mode,'blend',.7*data[0]+.2*color+.1*(1-err)-risk)
            for k in [.5,1]:
                check(mode,k,base-k*np.maximum(0,err-tol),tol)

if __name__=='__main__':
    with aloi.threadpool_limits(1):run()
