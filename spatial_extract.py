from distribution_extract import (np,cv2,Path,digest,crop,ThreadPoolExecutor,items,ROOT)


def cells(im):
    def block(a):
        return a.reshape(56,8,56,8,-1).transpose(0,2,1,3,4).reshape(56,56,64,-1)
    mask=cv2.erode((im.min(2)<235).astype('u1'),np.ones((5,5),'u1'))
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    grad=np.hypot(cv2.Sobel(gray,-1,1,0),cv2.Sobel(gray,-1,0,1))/4
    fg=block(mask)[:,:,:,0]>0
    valid=fg.sum(2)>=48
    if not valid.any():
        return np.zeros((3,16))
    pix=fg[valid]
    def means(x):
        return (block(x)[valid]*pix[:,:,None]).sum(1)/pix.sum(1)[:,None]
    r,g,b=means(im).T+8
    a,c=np.log(r/g),np.log(b/g)
    angle=(np.arctan2(c,a)+np.pi)/(2*np.pi)
    v=np.nanmedian(np.where(pix,block(grad)[valid][:,:,0],np.nan),axis=1)/(means(gray)[:,0]+16)
    cuts=np.array([.0025,.005,.01,.02,.04,.08,.16])
    def colors(n):
        return np.where(np.maximum(abs(a),abs(c))<.1,0,1+(angle*(n-1)).astype(int)%(n-1))
    def hist(x,n=16):
        return np.bincount(x,minlength=n)/len(x)
    independent=np.r_[hist(colors(8),8),hist(np.digitize(v,cuts),8)]/2
    col=colors(4)
    tex=np.digitize(v,cuts[1::2])
    joint=hist(4*col+tex)
    grid=np.full((58,58),-1)
    grid[1:-1,1:-1][valid]=tex
    y,x=np.nonzero(valid)
    adj=np.stack([grid[y+1+i,x+1+j] for i,j in [(1,0),(-1,0),(0,-1),(0,1)]],axis=1)
    ok=adj>=0
    weight=ok/np.maximum(1,ok.sum(1,keepdims=True))
    near=np.bincount((4*col[:,None]+adj)[ok],weights=weight[ok],minlength=16)
    return np.stack([independent,joint,near/max(1,near.sum())])


def profile(r):
    p=Path('abo')/r['file']
    assert digest(p)==r['sha256']
    return cells(crop(cv2.imread(str(p)))[0].copy())


if __name__=='__main__':
    cv2.setNumThreads(1)
    parts=[]
    with ThreadPoolExecutor(6) as pool:
        for batch in items():
            chosen=[r for g in batch[:22] for r in g]+[g[1+2*(j%2)] for j,g in enumerate(batch[22:])]
            parts.append(np.stack(list(pool.map(profile,chosen))))
    x=np.vstack(parts)
    assert np.isfinite(x).all() and np.allclose(x.sum(2),np.round(x.sum(2)))
    print(x.shape,'empty',(x.sum(2)==0).sum(0))
    np.savez(ROOT/'spatial.npz',*parts)
