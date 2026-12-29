"""Reconstruct validity for four-bit texture. Run from CameraLab."""
from haar_extract import (rows,cv2,ThreadPoolExecutor,extract,np,ROOT,table,defaultdict,save)


def pool(a,b):
    count=(a>0).astype(int)+(b>0)
    total=np.where(a>0,a.astype(float)-128,0)+np.where(b>0,b.astype(float)-128,0)
    z=total/np.maximum(count,1)*6/254
    code=np.where(count,1+np.rint((np.clip(z,-2,1)+2)*14/3),0).astype('u1')
    return code,(z<-2)|(z>1)


if __name__=='__main__':
    cv2.setNumThreads(1)
    records=rows()
    with ThreadPoolExecutor(6) as batch:
        values,thin=zip(*batch.map(extract,records))
    d=np.stack(values)
    with np.load(ROOT/'haar.npz') as prev:
        assert np.array_equal(prev['sha'],[r['sha256'] for r in records])
        assert np.array_equal(prev['tex'],d[:,:,0])
    tex=np.where(d[:,:,1]>0,0,d[:,:,0]).astype('u1')
    np.savez(ROOT/'edge-haar.npz',tex=tex,sha=[r['sha256'] for r in records])
    cats={r['spin']:r['category'] for r in table('azimuth-images')}
    audit=defaultdict(lambda:np.zeros(5,int))
    for i,r in enumerate(records):
        assert r['spin']==records[i^2]['spin']
        code,clip=pool(tex[i],tex[i^2])
        key=cats.get(r['spin'],'source'),int(r['degrees']),thin[i]
        audit[key]+=[1,(tex[i]==0).sum(),(code==0).sum(),clip.sum(),(tex[i]>0).sum()]
    save(ROOT/'edge-support.csv',[dict(category=c,angle=a,thin=t,images=n,missing=u,
        pooled_missing=p,clipped=z,valid=v) for (c,a,t),(n,u,p,z,v) in sorted(audit.items())])
    print(sum(audit.values()))
