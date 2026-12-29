"""Image-local normalization for quarter-turn matching."""
from native_image import cv2,np,profile,load,development_ids,OUT
from warp_extract import resize
from query_warp import save

K=np.ones((3,3),'u1')


def shape(m):
    constant=np.full(2,128/255)
    clean=(cv2.filter2D(m,-1,K,borderType=cv2.BORDER_CONSTANT)>=5).astype('u1')
    y=np.nonzero(clean if clean.any() else m)[0]
    if len(y)==0:
        return np.tile(constant,(3,1))
    relative=(y-y.min()+.5)/(y.max()-y.min()+1)
    return np.vstack([constant,np.quantile(relative,[[.1,.9],[.25,.75]])])


def canonical(im,m):
    rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    x,y,w,h=cv2.boundingRect(m)
    def measure(a,b):
        keep=cv2.erode(b,K,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        lab=cv2.cvtColor(a,cv2.COLOR_RGB2Lab)[keep]
        return profile(a,b),lab if len(lab)>=8 else lab[:0]
    if not w or cv2.erode(m,K,borderType=cv2.BORDER_CONSTANT,borderValue=0).sum()<8:
        return *measure(rgb,m),False
    size=tuple(max(1,round(210*d/max(w,h))) for d in (w,h))
    box=m[y:y+h,x:x+w]
    support=cv2.resize(box,size,interpolation=cv2.INTER_NEAREST)
    weight=cv2.resize(box.astype('f'),size)
    color=cv2.resize(rgb[y:y+h,x:x+w].astype('f')*box[:,:,None],size)
    a=np.rint(color/weight.clip(1e-6)[:,:,None]).clip(0,255).astype('u1')
    support[weight==0]=0
    p,pixels=measure(a,support)
    if len(pixels)<8:
        return *measure(rgb,m),True
    return p,pixels,False


def prepare(images,masks):
    p,pixels,fallback=zip(*(canonical(im,m) for im,m in zip(images,masks)))
    print('canonical fallback',sum(fallback),flush=True)
    return np.stack([shape(m) for m in masks]),np.stack(p),pixels


def stress(images,masks):
    rows=[]
    for arm in ('shift','small','large','clip'):
        def features(a,b):
            return np.rint(255*shape(b)),canonical(a,b)[0],resize(a,b,1)
        changes=[]
        for im,m in zip(images[::4][:32],masks[::4][:32]):
            x,y,w,h=cv2.boundingRect(m)
            if arm=='shift':
                a,b=[cv2.copyMakeBorder(z,13,0,19,0,cv2.BORDER_CONSTANT) for z in (im,m)]
            elif arm=='clip':
                a,b=im,m.copy()
                b[y+3*h//4:]=0
            else:
                r=.75 if arm=='small' else 1.25
                a=cv2.resize(im,None,fx=r,fy=r)
                b=cv2.resize(m,None,fx=r,fy=r,interpolation=cv2.INTER_NEAREST)
            q,p,f=features(im,m)
            z,s,g=features(a,b)
            changes.append([(q[1]!=z[1]).any(),(q[2]!=z[2]).any(),
                            abs(p.astype(float)-s).mean(),(p[0,0]>0)!=(s[0,0]>0),(f!=g).any()])
        a=np.array(changes)
        if arm=='shift':
            assert not a.any()
        rows.append(dict(arm=arm,n=len(a),q10=int(a[:,0].sum()),q25=int(a[:,1].sum()),
                         profile_mae=a[:,2].mean(),valid_changes=int(a[:,3].sum()),
                         neural_changes=int(a[:,4].sum())))
    save(OUT/'relative-stress.csv',rows)


def development(check=False):
    cv2.setNumThreads(1)
    data=np.load(OUT/'native-image.npz')
    ids=data['ids']
    assert set(ids.ravel())==set(development_ids())
    im,m=load(ids.ravel())
    im,m=im.reshape(-1,144,192,3),m.reshape(-1,144,192)
    if check:
        stress(im,m)
    bounds,p,pixels=prepare(im,m)
    assert np.array_equal(p[:,0,0]>0,data['valid'])
    return ids,bounds,p,pixels
