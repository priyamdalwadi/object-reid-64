from quarter_final import BASE,ROOT
import numpy as np
import cv2
import turn_input as source


def histogram(im,mask):
    mask=cv2.erode(mask,np.ones((3,3),'u1'))>0
    rgb=im[mask,::-1].astype(float)
    if not len(rgb):
        return np.zeros(12)
    r,g,b=rgb.T
    lum=rgb.max(1)
    hue=np.arctan2(1.732*(g-b),2*r-g-b)
    idx=np.floor(hue*4/np.pi+.5).astype(int)%8
    weak=(lum<15)|(np.ptp(rgb,1)<.18*lum)
    idx[weak]=8+np.digitize(lum[weak],[35,90,160])
    return np.bincount(idx,minlength=12)/len(rgb)


if __name__=='__main__':
    ids=np.loadtxt(BASE/'quartets.csv',skiprows=1,delimiter=',',usecols=[1,2,3,4],dtype=int).ravel()
    source.ANGLES=tuple(range(0,360,30))
    ims,ms=source.load(ids)
    hist=np.stack([histogram(im,m) for im,m in zip(ims.reshape(-1,144,192,3),ms.reshape(-1,144,192))])
    np.save(ROOT/'chroma.npy',hist.reshape(-1,12,12))
