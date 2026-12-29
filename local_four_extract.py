"""Run from CameraLab before local_four."""
from band_grad import manifest,cv2,crop,Path,hashlib,np,ROOT,ThreadPoolExecutor


def extract(r):
    path=Path('abo')/r['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    gray,_,mask=crop(cv2.imread(str(path)),regions=2)
    valid=cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,
                    borderValue=0).astype(bool)
    y,x=np.where(valid)
    w=mask.shape[1]
    span=np.where(mask.any(1),w-mask.argmax(1)-mask[:,::-1].argmax(1),0)/w
    widths=[a.mean() if len(a) else 0 for a in np.array_split(span,4)]
    freq=np.zeros(4)
    rough=-1
    if len(y)>=8:
        center=gray[y,x]
        prev=gray[y,x-1]>=center
        count,changes=np.zeros((2,len(y)),dtype='u1')
        for dy,dx in [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]:
            value=gray[y+dy,x+dx]>=center
            count+=value
            changes+=prev!=value
            prev=value
        assert (changes%2==0).all()
        bins=np.minimum(np.minimum(count,8-count),3)
        freq=np.bincount(bins[changes<=2],minlength=4)/len(y)
        rough=(changes>2).mean()
        assert np.isclose(freq.sum()+rough,1)
    values=np.r_[freq,widths]
    codes=1+np.rint(254*values)
    assert codes.min()>=1 and codes.max()<=255 and abs((codes-1)/254-values).max()<.002
    if rough<0:
        codes[:4]=0
    return codes.astype('u1'),rough


if __name__=='__main__':
    cv2.setNumThreads(1)
    records=manifest()
    with ThreadPoolExecutor(6) as pool:
        codes,rough=map(np.array,zip(*pool.map(extract,records)))
    print(codes.shape,(codes==0).sum(0),(codes==255).sum(0),(rough>=.1).sum())
    np.savez(ROOT/'local-four.npz',codes=codes,rough=rough,sha=[r['sha256'] for r in records])

