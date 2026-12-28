import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from opposite_pool import groups,BASE,csv
from final_eligible import CATS
from quarter_final import ROOT,digest
from quarter_extract import crop
from pathlib import Path


def profiles(r):
    path=Path('abo')/r['file']
    assert digest(path)==r['sha256']
    im=crop(cv2.imread(str(path)))[0].copy()
    mask=cv2.erode((im.min(2)<235).astype('u1'),np.ones((5,5),'u1'))>0
    if mask.sum()<8:
        return np.zeros(16,'u1')
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    l,a,b=cv2.cvtColor(im,cv2.COLOR_RGB2Lab)[mask].astype('f').T
    lap=abs(cv2.Laplacian(gray,cv2.CV_32F)[mask])
    grad=np.hypot(cv2.Sobel(gray,-1,1,0)[mask],cv2.Sobel(gray,-1,0,1)[mask])/4
    x=np.stack([l,2*np.hypot(a-128,b-128),48*np.log1p(lap),48*np.log1p(grad)])
    return (np.rint(np.quantile(x,[.125,.375,.625,.875],axis=1)).clip(0,254)+1).astype('u1').ravel()


def items():
    old={}
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite']:
        for r in csv.DictReader((BASE/(name+'.csv')).open()):
            old[r['spin'],int(r['degrees'])]=r
    for g in groups():
        yield [[old[k,i] for i in (0,90,180,270)] for k in g[:110]]
    new=list(csv.DictReader((BASE/'final-eligible.csv').open()))
    for cat,n in CATS.items():
        batch=[r for r in new if r['category']==cat and r['role']!='ref']
        assert len(batch)==4*(22+n)
        yield [batch[i:i+4] for i in range(0,len(batch),4)]


if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as pool:
        parts=[]
        for batch in items():
            chosen=[r for g in batch[:22] for r in g]+[g[1+2*(j%2)] for j,g in enumerate(batch[22:])]
            a=np.stack(list(pool.map(profiles,chosen)))
            print(len(a),int((a[:,0]==0).sum()),flush=True)
            parts.append(a)
        np.savez(ROOT/'distribution.npz',*parts)
