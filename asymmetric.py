"""Open-set two-candidate evaluation. Scores indexed by start, query, gallery."""
from itertools import combinations
import csv
import numpy as np

PROBES=(*range(0,71,10),90,160,-5,5)
SLOTS=[0,4,10,14]

def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)

def ortho(dim,width=512):
    a=np.random.default_rng(2026).standard_normal((max(dim,width),min(dim,width)))
    q,r=np.linalg.qr(a)
    q*=np.sign(r.diagonal())
    return (q if dim>=width else q.T).astype('f')

def cosine(x,kind):
    refs=x[:,(np.arange(72)[:,None]+SLOTS)%72].mean(axis=2)
    if kind=='binary':
        packed=np.packbits(refs>=0,axis=-1)
        assert packed[0,0].nbytes==64
        refs=np.unpackbits(packed,axis=-1).astype('f')*2-1
    g=norm(refs).transpose(1,2,0)
    q=norm(x).transpose(1,0,2)
    return lambda angle: np.roll(q,-angle//5,axis=0)@g

def calibrate(dev,make):
    impostors=[]
    for i,j in combinations(range(8),2):
        fn=make(dev[[i,j]],np.delete(dev,[i,j],axis=0))
        for d in PROBES[:8]:
            impostors.append(fn(d)[:,[0,1],[1,0]])
    return float(np.quantile(np.stack(impostors),.9975))

def measure(s,t,lead=.05):
    a,b=np.array(list(combinations(range(12),2))).T
    c=np.array([[k for k in range(12) if k not in pair] for pair in zip(a,b)]).T
    x,y=np.concatenate((s[:,a,a],s[:,b,b])),np.concatenate((s[:,a,b],s[:,b,a]))
    u,v=s[:,c,a],s[:,c,b]
    def eligible(w,l):
        return (w>l)&(w-l>=lead)
    good=np.where(eligible(x,y),x,-np.inf)
    bad=np.where(eligible(y,x),y,-np.inf)
    neg=np.where(eligible(u,v)|eligible(v,u),np.maximum(u,v),-np.inf)
    assert x.size==9504 and neg.size==47520
    post=np.sort(neg.ravel())[::-1][neg.size//100]
    return [int((good>t).sum()),int((bad>t).sum()),int((neg>t).sum()),
            int((x>y).sum()),int((good>post).sum())]

def test(name,data,make,lead=.05):
    for split in range(5):
        dev,test=np.split(np.roll(data,-4*split,axis=0),[8])
        t=calibrate(dev,make)
        fn=make(test,dev)
        for d in PROBES:
            yield [name,split,d,t,*measure(fn(d),t,lead)]

def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow('method split angle threshold correct wrong false_accept forced_correct diagnostic_correct'.split())
        w.writerows(rows)
    for m in dict.fromkeys(r[0] for r in rows):
        v=np.array([r[4:] for r in rows if r[0]==m]).reshape(5,len(PROBES),5)
        rates=v*100/np.array([9504,9504,47520,9504,9504])
        rec=rates[:,:,0].mean(axis=0)
        print(m,'prior/0/90/160/worst160/maxWrong/maxFAR/forced160/diag160',
              np.round([rec[:8].mean(),rec[0],rec[8],rec[9],min(rates[:,9,0]),
                        rates[:,:,1].max(),rates[:,:,2].max(),*rates[:,9,3:].mean(0)],2))

def run():
    v2=np.load('features/dinov2.npy')
    rows=[]
    for name,data in [('v1',np.load('coil-cls.npy')),('cls',v2[:,:,:768]),('both',v2)]:
        proj=ortho(data.shape[-1])
        for kind in ('float','projected','binary'):
            def make(v,dev):
                x=norm(v-dev.mean(axis=(0,1)))
                if kind!='float': x=x@proj
                return cosine(x,kind)
            rows.extend(test(name+'-'+kind,data,make))
    save('asymmetric.csv',rows)

if __name__=='__main__': run()
