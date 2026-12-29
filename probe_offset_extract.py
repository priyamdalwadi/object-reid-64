"""Run from CameraLab after side_delta_extract."""
from band_grad import manifest,Path,hashlib,cv2,crop,np,ROOT,ThreadPoolExecutor


def extract(r):
    p=Path('abo')/r['file']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    h,w=crop(cv2.imread(str(p)),regions=2)[2].shape
    return w,h


if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as pool:
        wh=np.stack(list(pool.map(extract,manifest())))
    assert wh.shape==(6024,2) and wh.min()>0
    assert np.array_equal(2*wh[:,0]<wh[:,1],np.load(ROOT/'side-delta.npy')[:,-1])
    np.save(ROOT/'probe-wh.npy',wh)
