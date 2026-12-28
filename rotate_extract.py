from opposite_extract import extract
from distribution_extract import items,profiles,ROOT,ThreadPoolExecutor,np,cv2


def missing(batch):
    return [r for j,g in enumerate(batch[22:]) for i,r in enumerate(g) if i!=1+2*(j%2)]


if __name__=='__main__':
    cv2.setNumThreads(1)
    batches=list(items())
    records=[r for b in batches[6:] for r in missing(b)]
    assert len(records)==897
    with ThreadPoolExecutor(6) as workers:
        jobs=[workers.submit(profiles,r) for b in batches for r in missing(b)]
        extract(records,'rotate-neural')
        a=np.stack([f.result() for f in jobs])
    print(a.shape,'empty',int(sum(a[:,0]==0)))
    assert a.shape==(2481,16)
    np.save(ROOT/'rotate-profile.npy',a)
