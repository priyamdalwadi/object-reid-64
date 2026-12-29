"""From CameraLab. Cache only image-local summaries."""
from band_grad import manifest,cv2,crop,Path,hashlib,np,ROOT,ThreadPoolExecutor
from threadpoolctl import threadpool_limits


def extract(r):
    path=Path('abo')/r['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    lab,_,mask=crop(cv2.imread(str(path)),regions=True)
    x=lab[mask].astype(float)
    assert len(x)>0
    if len(x)>4096:
        x=x[np.linspace(0,len(x)-1,4096).round().astype(int)]
    x=(x-[0,128,128])*[100/255,1,1]
    mean=x.mean(0)
    channel=x[:,x.var(0).argmax()]
    c=x[[abs(channel-a).argmin() for a in np.percentile(channel,[10,90])]]
    if np.array_equal(*c):
        c=x[[channel.argmin(),channel.argmax()]]
    for _ in range(10):
        second=2*(x@(c[1]-c[0]))>(c[1]@c[1]-c[0]@c[0])
        w=second.mean()
        if w==0 or w==1:
            return np.stack([mean,mean]),[1.,0.],mean
        b=x[second].mean(0)
        c=np.stack([(mean-w*b)/(1-w),b])
    assert np.allclose((1-w)*c[0]+w*c[1],mean)
    return c,[1-w,w],mean


if __name__=='__main__':
    cv2.setNumThreads(1)
    records=manifest()
    with threadpool_limits(1),ThreadPoolExecutor(5) as pool:
        centers,weights,mean=map(np.array,zip(*pool.map(extract,records)))
    print('shape, degenerate, small',centers.shape,(weights.min(1)==0).sum(),(weights.min(1)<.05).sum())
    np.savez(ROOT/'face-palette.npz',centers=centers,weights=weights,mean=mean,
             sha=[r['sha256'] for r in records])
