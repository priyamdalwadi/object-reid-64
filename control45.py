"""Round 45. Post-hoc controls following v2/CONTROL.md."""
import numpy as np
from prepare27 import ORDER
from validate44 import panels,read,save,large,records,matcher,T,measurements,ANGLES,aloi
from diagnose28 import boundary
from transfer27 import decisions,SPLITS

def matrices(ids,raw):
    c=measurements(raw,'top')
    q,h,r,b,_=records(ids,c)
    return np.stack([v for _,v in matcher(q,h,r,c,b)]).astype(float)

def paired(ids,m,file):
    rows=read(file)
    directions=[(ids.index(int(r[i])),ids.index(int(r[j]))) for r in rows for i,j in [('a','b'),('b','a')]]
    a,b=np.array(directions).T
    assert len(a)==len(set(a))==20
    return m[:,a,a],m[:,a,b]

def main():
    ids=ORDER[60:100]
    cal=matrices(ids,np.load('features/cue39.npy')[60:100])
    groups=[cal[:,:,i:i+20,i:i+20] for i in (0,20)]
    sizes={k:boundary(groups,.005*2/k,False) for k in (2,12,20)}
    assert sizes[2]==T
    gap=ANGLES.index(160)
    _,a=paired(ids,cal[gap],'v2/calibration_pairs')
    p=np.nextafter(np.partition(a.ravel(),-8)[-8],np.inf)
    assert (a>=p).sum()<=7
    print(sizes,p,(a>=p).sum())
    clean=np.all((np.arange(72)[:,None]+[0,4,10,14,32])%72!=0,axis=1)
    out=[]
    raw=np.load('features/cue44.npy')
    original=read('v2/gallery')
    for j,ids in enumerate(panels):
        s=matrices(ids,raw[60*j:60*(j+1)])
        own,other=paired(ids,s[gap],f'v2/pairs{j}')
        for k,t in sizes.items():
            for label,cut in [('fixed',T),('size',t),('pair',max(T,p)),('joint',max(p,t))]:
                row=large(j,s[gap],k,cut)
                if label=='fixed':
                    ref=next(r for r in original if int(r['panel'])==j and int(r['k'])==k)
                    assert all(row[key]==int(ref[key]) for key in ['correct','wrong','false_accept'])
                hit=(own>other)&(own>=cut)
                false=other>=cut
                row.update(rule=label,cutoff=cut,raw_pair_cut=p,calibration_crossings=int((a>=cut).sum()),
                    pair_correct=hit.sum(),direct_false=false.sum(),worst_direction=false.sum(0).max(),
                    clean_correct=hit[clean].sum(),clean_false=false[clean].sum())
                if k==2:
                    v=np.array([[[(z>=cut).sum() for z in decisions(m,pool+off)]
                         for off in (0,20,40) for pool in SPLITS] for m in s])
                    row.update(ordinary_R=v[gap,:,0].mean()/9504,ordinary_min_group=v[gap,:,0].reshape(3,5).mean(1).min()/9504,
                        max_wrong=v[:,:,1].max()/9504,max_FA=v[:,:,2].max()/47520)
                out.append(row)
    save('v2/controls',out)

if __name__=='__main__':
    with aloi.threadpool_limits(1):main()
