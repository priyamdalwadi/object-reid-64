"""Run from CameraLab. No saved query features in public repository."""
from band_grad import manifest,Path,hashlib,cv2,crop,np,ROOT,ThreadPoolExecutor


def extract(r):
    p=Path('abo')/r['file']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    lab,e,m=crop(cv2.imread(str(p)),regions=True)
    h,w=m.shape
    def code(rows,sl):
        idx=slice(rows[0],rows[-1]+1)
        keep=m[idx,sl]
        if keep.sum()<8:
            return np.zeros(4)
        a=list(lab[idx,sl][keep].mean(0))+[3*e[idx,sl][keep].mean()]
        return 1+np.clip(np.rint(np.array(a)*254/255),0,254)
    bands=np.array_split(np.arange(h),4)
    return np.r_[np.concatenate([code(b,slice(None)) for b in bands]),
                 np.concatenate([code(b,s) for b in bands for s in
                    (slice(0,w//2),slice(w-w//2,w))]),2*w<h].astype('u1')


if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as pool:
        x=np.stack(list(pool.map(extract,manifest())))
    assert x.shape==(6024,49)
    assert np.array_equal(x[:,3:16:4],np.load(ROOT/'band-grad.npy')[:,0])
    np.save(ROOT/'side-delta.npy',x)
