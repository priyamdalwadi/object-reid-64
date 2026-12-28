"""Recreate catalog measurements on prior ALOI development composites."""
import os
os.environ["USE_TF"]="0"
from turn_input import development_ids,load,cv2,np
from quarter_extract import crop,OUT,BASE
from concurrent.futures import ThreadPoolExecutor


def geometry(im):
    scale=640/max(im.shape[:2])
    im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    support=(im.min(2)<235).astype('uint8')
    support=cv2.morphologyEx(support,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,marks,stats,_=cv2.connectedComponentsWithStats(support,8)
    select=stats[:,4]>max(8,support.size*.0005)
    select[0]=False
    mask=select[marks].astype('uint8')
    fallback=mask.mean()<.015
    if fallback:
        mask[:]=1
    x,y,w,h=cv2.boundingRect(mask)
    lo,hi=(np.quantile(np.nonzero(mask)[0],[.01,.99])+.5)/len(mask)
    shape=[a.mean() for a in np.array_split(mask[y:y+h,x:x+w],4)]
    return [lo,hi,*shape]


def profile(im):
    mask=cv2.erode((im.min(2)<235).astype('u1'),np.ones((5,5),'u1'))>0
    if mask.sum()<8:
        return np.zeros((4,6),'u1')
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    l,a,b=cv2.cvtColor(im,cv2.COLOR_RGB2Lab)[mask].astype('f').T
    lap=abs(cv2.Laplacian(gray,cv2.CV_32F)[mask])
    grad=np.hypot(cv2.Sobel(gray,-1,1,0)[mask],cv2.Sobel(gray,-1,0,1)[mask])/4
    x=np.stack([l,2*np.hypot(a-128,b-128),48*np.log1p(lap),48*np.log1p(grad),a,b])
    return (np.rint(np.quantile(x,[.125,.375,.625,.875],axis=1)).clip(0,254)+1).astype('u1')


def process(im):
    rgb,_,lab,fallback=crop(im)
    return profile(rgb.copy()),geometry(im),lab,fallback


if __name__=='__main__':
    cv2.setNumThreads(1)
    ids=np.loadtxt(BASE/'turn-dev.csv',delimiter=',',dtype=int).T
    assert ids.shape==(3,140) and set(ids.ravel())==set(development_ids())
    assert np.array_equal(ids,np.loadtxt(OUT/'turn-dev.csv',delimiter=',',dtype=int).T)
    im,mask=load(ids.ravel())
    frames=np.where(mask[...,None]>0,im,255).reshape(-1,144,192,3)
    with ThreadPoolExecutor(6) as workers:
        p,v,lab,fallback=map(np.stack,zip(*workers.map(process,frames)))
    assert np.array_equal(lab,np.load(OUT/'turn-dev.npz')['lab'])
    empty=~mask.any((2,3)).ravel()
    valid=(p[:,0,0]>0)&~empty
    assert np.isfinite(v).all()
    print('views',len(valid),'empty',empty.sum(),'crop fallback',fallback.sum(),'invalid',sum(~valid))
    np.savez(OUT/'physical.npz',p=p,v=v,valid=valid,empty=empty,fallback=fallback,ids=ids)
