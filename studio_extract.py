from distribution_extract import items,cv2,np,Path,digest,ThreadPoolExecutor,ROOT


def extract(r):
    path=Path('abo')/r['file']
    assert digest(path)==r['sha256']
    im=cv2.imread(str(path))
    scale=640/max(im.shape[:2])
    im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    support=(im.min(2)<235).astype('uint8')
    support=cv2.morphologyEx(support,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,marks,stats,_=cv2.connectedComponentsWithStats(support,8)
    select=stats[:,4]>max(8,support.size*.0005)
    select[0]=False
    mask=select[marks].astype('uint8')
    fallback=mask.mean()<.015
    if fallback:
        mask[:]=1
    x,y,w,h=cv2.boundingRect(mask)
    lo,hi=(np.quantile(np.nonzero(mask)[0],[.01,.99])+.5)/len(mask)
    shape=[a.mean() for a in np.array_split(mask[y:y+h,x:x+w],4)]
    return [lo,hi,*shape,int(fallback)]


if __name__=='__main__':
    cv2.setNumThreads(1)
    parts=[]
    with ThreadPoolExecutor(6) as workers:
        for batch in items():
            rows=[r for g in batch for r in g]
            assert all(int(r['degrees'])==90*(i%4) for i,r in enumerate(rows))
            x=np.stack(list(workers.map(extract,rows)))
            assert np.isfinite(x).all()
            print(len(x),x[:,-1].sum(),flush=True)
            parts.append(x)
    np.savez(ROOT/'studio.npz',*parts)
