"""Run from CameraLab, no independent data."""
from band_grad import manifest,Path,hashlib,cv2,crop,np,ROOT,ThreadPoolExecutor,save,table
import csv
from collections import defaultdict


def rows():
    with Path('abo/pose-fold-manifest.csv').open() as f:
        return manifest()+list(csv.DictReader(f))[960:]


def contrast(x,m,k):
    if min(m.shape)<k:
        return None
    def rect(a,h,w):
        return a[h:,w:]-a[h:,:-w]-a[:-h,w:]+a[:-h,:-w]
    valid=rect(m,k,k)==k*k
    if not valid.any():
        return None
    h=k//2
    a,b=rect(x,k,h),rect(x,h,k)
    dx=a[:,h:]-a[:,:-h]
    dy=b[h:]-b[:-h]
    return (np.abs(dx[valid]).mean()+np.abs(dy[valid]).mean())/(k*k)


def extract(r):
    p=Path('abo')/r['file']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    lab,_,m=crop(cv2.imread(str(p)),regions=True)
    vals=np.zeros((4,3),int)
    for j,idx in enumerate(np.array_split(np.arange(len(m)),4)):
        if m[idx].sum()<8:
            continue
        x=cv2.integral(lab[idx],sdepth=cv2.CV_64F)
        mask=cv2.integral(m[idx].astype('u1'))
        a,b=[contrast(x,mask,k) for k in (2,8)]
        if b is None:
            vals[j]=128,1,0
            continue
        z=np.log2((a+1)/(b+1))
        vals[j]=1+int(np.rint((np.clip(z,-3,3)+3)*254/6)),0,int(abs(z)>3)
    return vals,int(2*m.shape[1]<m.shape[0])


if __name__=='__main__':
    cv2.setNumThreads(1)
    records=rows()
    assert len(records)==6984
    with ThreadPoolExecutor(6) as pool:
        values,thin=zip(*pool.map(extract,records))
    codes=np.stack(values)
    tex=codes[:,:,0].astype('u1')
    base=np.load(ROOT/'side-delta.npy')[:,3:16:4]
    assert np.array_equal(tex[:6024]>0,base>0)
    np.savez(ROOT/'haar.npz',tex=tex,sha=[r['sha256'] for r in records])
    cats={r['spin']:r['category'] for r in table('azimuth-images')}
    audit=defaultdict(lambda:np.zeros(6,int))
    for i,r in enumerate(records):
        opp=i^2
        assert r['spin']==records[opp]['spin']
        a,b=tex[i].astype(float),tex[opp]
        ok=(a>0)&(b>0)
        key=cats.get(r['spin'],'source'),int(r['degrees']),thin[i]
        audit[key]+=[1,(a>0).sum(),*codes[i,:,1:].sum(0),ok.sum(),(ok&(abs(a-b)>128)).sum()]
    save(ROOT/'haar-support.csv',[dict(category=c,angle=a,thin=t,images=n,valid=v,neutral=u,
        clipped=z,opposed=o,step_clip=d) for (c,a,t),(n,v,u,z,o,d) in sorted(audit.items())])
    print(sum(audit.values()))
