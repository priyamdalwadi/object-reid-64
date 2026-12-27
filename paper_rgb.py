"""Retrospective fixed and recalibrated comparisons on the same trials."""
import csv
from validate41 import NEW,ROOT,T,records,matcher,measurements,np,aloi
from sat40 import err,interval
from prepare27 import ORDER
from diagnose28 import boundary
from transfer27 import SPLITS,decisions,ANGLES

def parts(ids,raw):
    c=measurements(raw,'top')
    q,h,r,blank,_=records(ids,c)
    s=np.stack([v for _,v in matcher(q,h,r,c,blank)])
    return s,.5*err(c,interval(c))

def reconstruct(p,mode):
    s,e=p
    if mode=='both':return s
    if mode=='neither':return s+e.sum(-1)
    return s+e[...,int(mode=='saturation')]

def run():
    raw=np.load(ROOT/'cue39.npy')
    cal=[parts(ORDER[j:j+20],raw[j:j+20]) for j in [60,80]]
    test=parts(NEW,np.load(ROOT/'cue41.npy'))
    with open('screen41.csv') as f:
        pairs=[(NEW.index(int(r['a'])),NEW.index(int(r['b']))) for r in csv.DictReader(f)]
    with open('validation41.csv') as f:
        expected=[[int(r[k]) for k in ['correct','wrong','false_accept']] for r in csv.DictReader(f)]
    with open('validation41-pairs.csv') as f:
        direct=[[int(r[k]) for k in ['correct','direct_false']] for r in csv.DictReader(f)]
    with open('rgb-controls.csv','w',newline='') as f,open('rgb-pair-controls.csv','w',newline='') as p:
        w=csv.writer(f)
        u=csv.writer(p)
        w.writerow('mode calibration cutoff group split angle correct wrong false_accept'.split())
        u.writerow('mode calibration cutoff angle query other correct direct_false'.split())
        for mode in ['both','saturation','position','neither']:
            s=reconstruct(test,mode)
            t=boundary([reconstruct(v,mode) for v in cal],.005,False)
            for policy,cut in [('fixed',T),('recalibrated',t)]:
                results=[]
                dirs=[]
                for d,m in zip(ANGLES,s):
                    for j in range(3):
                        for split,idx in enumerate(SPLITS):
                            row=[int((v>=cut).sum()) for v in decisions(m,idx+20*j)]
                            w.writerow([mode,policy,cut,j,split,d,*row])
                            results.append(row)
                    for a,b in pairs:
                        for i,k in [(a,b),(b,a)]:
                            own,other=m[:,i,i],m[:,i,k]
                            row=[int(((own>=cut)&(own>other)).sum()),int((other>=cut).sum())]
                            u.writerow([mode,policy,cut,d,NEW[i],NEW[k],*row])
                            dirs.append(row)
                if mode=='both':
                    assert results==expected and dirs==direct and abs(t-T)<1e-6
                v=np.array(results).reshape(12,15,3)
                print(mode,policy,cut,v[9,:,0].mean()/95.04,v[:,:,2].max()/475.2,np.array(dirs).reshape(12,20,2)[9].sum(0))
if __name__=='__main__':
    with aloi.threadpool_limits(1):run()
