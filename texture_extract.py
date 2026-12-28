"""Extract foreground-only local pattern and color similarity statistics."""
from distribution_extract import items,cv2,np,Path,crop,digest,ThreadPoolExecutor,ROOT


def lbp(gray,mask):
    y,x=np.nonzero(cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'),
                             borderType=cv2.BORDER_CONSTANT,borderValue=0))
    if len(y)<8:
        return np.full(6,np.nan)
    mid=gray[y,x]
    offsets=[(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    bits=np.stack([gray[y+i,x+j]>=mid for i,j in offsets])
    count=bits.sum(0)
    flips=(bits!=np.roll(bits,1,axis=0)).sum(0)
    bins=np.where(flips<=2,np.minimum(count,8-count),5)
    return np.bincount(bins,minlength=6)/len(y)


def neighbors(lab,mask,n):
    values=[]
    for a,b in [(np.s_[:-n,:],np.s_[n:,:]),(np.s_[:,:-n],np.s_[:,n:])]:
        ok=mask[a]&mask[b]
        if ok.sum()<8:
            continue
        delta=lab[a]-lab[b]
        d=np.einsum('ijk,ijk->ij',delta,delta)[ok]
        values.append([(d<=9).mean(),(d<=144).mean()])
    return np.mean(values,0) if values else np.full(2,np.nan)


def extract(r):
    path=Path('abo')/r['file']
    assert digest(path)==r['sha256']
    im=crop(cv2.imread(str(path)))[0].copy()
    mask=cv2.erode((im.min(2)<235).astype('u1'),np.ones((5,5),'u1'))>0
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB).astype('f')
    lab[:,:,0]*=100/255
    return np.concatenate([lbp(gray,mask)]+[neighbors(lab,mask,n) for n in [1,4,16]])


if __name__=='__main__':
    cv2.setNumThreads(1)
    parts=[]
    with ThreadPoolExecutor(6) as workers:
        for batch in items():
            rows=[r for g in batch for r in g]
            assert all(int(r['degrees'])==90*(i%4) for i,r in enumerate(rows))
            x=np.stack(list(workers.map(extract,rows)))
            print(x.shape,np.isnan(x).sum(0),flush=True)
            parts.append(x)
    np.savez(ROOT/'texture.npz',*parts)
