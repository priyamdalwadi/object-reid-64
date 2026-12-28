"""Image functions shared by the archived and live RGB paths."""
import cv2
import numpy as np

def preprocess(img,mask):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    m=mask>0
    fallback=not (m&(gray>10)).any()
    if fallback:
        m=gray>10 if gray.max()>10 else np.ones_like(m)
    rows,cols=np.where(m)
    part=np.where(m[:,:,None],img,0)[rows.min():rows.max()+1,cols.min():cols.max()+1]
    h,w=part.shape[:2]
    n=max(h,w)
    canvas=np.zeros((n,n,3),np.uint8)
    a,b=(n-h)//2,(n-w)//2
    canvas[a:a+h,b:b+w]=part
    x=cv2.resize(canvas,(128,128),interpolation=cv2.INTER_LINEAR)
    y=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    rgb=cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
    good=y>10
    if not good.any():
        return rgb,np.full((3,16),1/16),fallback,True
    ab=cv2.cvtColor(x,cv2.COLOR_BGR2LAB)[good,1:].astype(int)-128
    norm=rgb[good]/rgb[good].sum(1,keepdims=True)
    hue,sat,_=cv2.cvtColor(x,cv2.COLOR_BGR2HSV)[good].T
    def joint(v,bins):
        i,j=np.digitize(v[:,:2],bins).T
        return 4*i+j
    labels=[joint(ab,[-20,0,20]),joint(norm,[.26,.33,.40]),np.where(sat<50,12+y[good]//64,hue//15)]
    return rgb,np.array([np.bincount(k,minlength=16)/len(k) for k in labels]),fallback,False

names='height width area center aspect top bottom satpos glow red green blue bright spread sat'.split()+[f'{k}{i}' for k in ['w','l','s'] for i in range(8)]
def desc(im,m):
    valid=(m>0)&(im.max(2)>10)
    if not valid.any():valid=im.max(2)>10
    if not valid.any():return np.zeros(len(names))
    r,c=np.where(valid)
    height,width=np.ptp(r)+1,np.ptp(c)+1
    pos=(r-r.min()+.5)/height
    rgb=im[valid,::-1].astype(float)
    value=rgb.max(-1)
    sat=np.ptp(rgb,axis=1)/value
    hit=sat>=.4
    satpos=pos[hit].mean() if hit.any() else .5
    glow=np.average(pos,weights=value)
    groups=(pos*8).astype(int)
    width_profile=np.bincount(groups,minlength=8)*8/height/width
    def profile(x):
        return np.bincount(groups,weights=x,minlength=8)/np.maximum(1,np.bincount(groups,minlength=8))
    return np.r_[height,width,len(r),pos.mean(),width/height,r.min(),r.max(),satpos,glow,
                 rgb.mean(0),value.mean(),value.std(),sat.mean(),width_profile,profile(value),profile(sat)]
