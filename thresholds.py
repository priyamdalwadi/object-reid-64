"""Genuine, external-negative and diagnostic operating points."""
from itertools import combinations
import csv
import numpy as np
from compare_encoders import cases
from reflection import fixed
from asymmetric import save

def negatives(scores,ids):
    a,b=np.array(list(combinations(ids,2))).T
    c=np.array([[i for i in ids if i not in pair] for pair in zip(a,b)]).T
    out=[]
    for s in scores:
        u,v=s[:,c,a],s[:,c,b]
        out.append(np.where(u!=v,np.maximum(u,v),-np.inf).ravel())
    return np.stack(out)

def boundary(n,rate):
    k=int(np.ceil(rate*n.shape[-1]))-1
    return float(-np.partition(-n,k,axis=-1)[:,k].min())

def ceiling(s):
    v=s[:,:,14:,14:]
    t=max(boundary(negatives(v,np.roll(np.arange(20),-4*k)[8:]),.01) for k in range(5))
    r=list(fixed('posthoc',v,np.nextafter(t,np.inf)))
    return [100*np.mean([row[4] for row in r if row[2]==160])/9504,
            100*max(row[6] for row in r)/47520]

def external(s):
    neg=negatives(s,range(14))
    t=boundary(neg,.009)
    assert ((neg>t).mean(axis=1)<.009).all()
    return t

if __name__=='__main__':
    rows=[]
    with open('bounds.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','retrospective_max_recall','max_FAR'])
        for name,s in cases():
            b=ceiling(s)
            print(name,b)
            w.writerow([name,*b])
            if name=='siglip2-blend':
                true=s[9,:,np.arange(14),np.arange(14)]
                for label,t,lead in [('external',np.nextafter(external(s),np.inf),0),('positive',np.quantile(true,.15),0),
                                     ('early',np.quantile(negatives(s[:8],range(14)),.991),0),
                                     ('fixed',.80,.05)]:
                    rows.extend(fixed(label,s[:,:,14:,14:],t,lead))
    save('thresholds.csv',rows)
