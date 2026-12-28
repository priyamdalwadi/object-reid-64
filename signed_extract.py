from distribution_extract import items,cv2,np,Path,crop,digest,ThreadPoolExecutor,ROOT


def extract(r):
    path=Path('abo')/r['file']
    assert digest(path)==r['sha256']
    im=crop(cv2.imread(str(path)))[0].copy()
    mask=cv2.erode((im.min(2)<235).astype('u1'),np.ones((5,5),'u1'))>0
    if mask.sum()<8:
        return np.zeros(16,'u1')
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    ab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB)[mask,1:].astype('f').T
    parts=list(ab)
    for sigma in [1,4]:
        def blur(v):
            return cv2.GaussianBlur(v,(0,0),sigma)[mask]
        residual=abs(gray[mask]-blur(gray*mask)/blur(mask.astype('f')))
        parts.append(48*np.log1p(residual))
    x=np.quantile(np.stack(parts),[.125,.375,.625,.875],axis=1)
    return (1+np.rint(x).clip(0,254)).astype('u1').ravel()


if __name__=='__main__':
    cv2.setNumThreads(1)
    out=[]
    with ThreadPoolExecutor(6) as pool:
        for batch in items():
            rows=[r for g in batch for r in g]
            assert all(int(r['degrees'])==90*(i%4) for i,r in enumerate(rows))
            x=np.stack(list(pool.map(extract,rows)))
            print(len(x),sum(x[:,0]==0),sum((x.reshape(-1,4,4)[:,:,2:]<=1).all((1,2))),flush=True)
            out.append(x)
    np.savez(ROOT/'signed.npz',*out)
