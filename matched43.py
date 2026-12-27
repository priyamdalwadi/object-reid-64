"""Round 43. Read cached frozen features from rewind-lab. No model selection."""
import csv
import numpy as np
from paper_gray import dataset, IDX, norm, variants, threshold, aloi
from validate41 import NEW, ROOT, records, measurements, matcher, T
from hard38 import features, decode, ORDER
from transfer27 import ANGLES, SPLITS, decisions
from diagnose28 import boundary

def read(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def codec(data,n,method,hybrid,seed=2026):
    widths=(32,16) if hybrid else (42,22)
    qs,gs=[],[]
    for x,k,w in zip(data,widths,[2,1]):
        if method=='pq':
            g=next(a for m,a in variants(x[:n],x,4*k,seed) if m=='pq256')
            g=norm(g.reshape(x.shape))
            q=x*w/3
        else:
            z=x@np.random.default_rng(seed).normal(size=(x.shape[-1],8*k)).astype('f')
            bits=np.packbits(z[:,IDX].mean(2)>=0,axis=-1)
            assert bits[0,0].nbytes==k
            g=decode(bits)
            if method=='hamming':
                # Exact multiples of 1/(3*8*42*22) before normalization.
                q=decode(np.packbits(z>=0,axis=-1))*(w*42*22//k)
            else:
                q=z/np.abs(z).sum(-1,keepdims=True)*(w/3)
        qs.append(q)
        gs.append(g)
    return np.concatenate(qs,-1),np.concatenate(gs,-1)

def scores(q,g,method):
    scale=3*8*42*22 if method=='hamming' else 1
    return np.stack([np.roll(q,-d//5,axis=1).transpose(1,0,2)@g.transpose(1,2,0)
                     for d in ANGLES]).astype(float)/scale

def hybrid_rgb(q,g,h,rec,cues,blank):
    # The first 114 rows are bank identities, remaining rows calibration and test.
    def near(a,b):
        return (a[114:]@b[:,::6].reshape(-1,b.shape[-1]).T).reshape(100,72,len(b),12).max(-1)
    ctx=[(near(q,g[r]),near(g,q[r])) for r in (slice(54),slice(54,114))]
    z=np.unpackbits(rec[:,:,48:60],axis=-1).reshape(100,72,16,6)@(2.**np.arange(6))
    z=norm(z)
    lo,hi=np.split(rec[:,:,60:]/255,2,axis=-1)
    out=[]
    for d,m in zip(ANGLES,scores(q[114:],g[114:],'continuous')):
        for j in range(72):
            i=(j+d//5)%72
            color=1-np.sqrt(np.maximum(0,1-np.sqrt(h[:,i])@z[:,j].T))
            p=[np.minimum(a[:,i,None],b[None,:,j]).max(-1) for a,b in ctx]
            v=cues[:,i,None]
            delta=np.abs(v-np.clip(v,lo[None,:,j],hi[None,:,j])).sum(-1)
            m[j]=.75*m[j]+.25*color-.1*p[0]-.2*p[1]-.5*delta
            m[j,blank[:,i]]=-np.inf
        out.append(m)
    return np.stack(out)

rows=[]
pairs=[]
def evaluate(track,method,t,s):
    for d,m in zip(ANGLES,s):
        for group in range(len(m[0])//20):
            for j,pool in enumerate(SPLITS):
                a,b,c=[int((v>=t).sum()) for v in decisions(m,pool+20*group)]
                rows.append(dict(track=track,method=method,cutoff=t,group=group,split=j,
                                 angle=d,correct=a,wrong=b,false_accept=c))
        if track=='RGB':
            for r in read('screen41'):
                for a,b in [(r['a'],r['b']),(r['b'],r['a'])]:
                    i,k=NEW.index(int(a)),NEW.index(int(b))
                    own,other=m[:,i,i],m[:,i,k]
                    pairs.append(dict(method=method,angle=d,query=a,other=b,
                        correct=int(((own>=t)&(own>other)).sum()),direct_false=int((other>=t).sum())))

def run():
    bank,test=dataset()
    with np.load(ROOT/'gray42.npz') as f:
        gray=[np.concatenate([bank[i],test[i],f[k]]) for i,k in enumerate(['x','y'])]
    assert len(gray[0])==108
    for method in ['hamming','independent','pq']:
        q,g=codec(gray,54,method,False)
        s=scores(q[54:],g[54:],method)
        cal=s[:,:,:14,:14]
        t=.5*(threshold(cal)+np.quantile(np.diagonal(cal[9],axis1=1,axis2=2),.15))
        for label,start in [('COIL20',14),('ALOI',34)]:
            evaluate(label,method,t,s[:,:,start:start+20,start:start+20])
    for r in read('gray-controls'):
        if r['reference']=='1':
            rows.append(dict(track=r['dataset'],method='hybrid-'+r['method'],cutoff=r['cutoff'],
                group=0,**{k:int(r[k]) for k in ['split','angle','correct','wrong','false_accept']}))
    for name,file in [('COIL20','common'),('ALOI','aloi')]:
        assert sorted((r['split'],r['angle'],r['correct'],r['wrong'],r['false_accept']) for r in rows
             if r['track']==name and r['method']=='hybrid-orthogonal')==sorted(
             tuple(int(r[k]) for k in ['split','angle','correct','wrong','false_accept']) for r in read(file)
             if r.get('method','bothmin-0-0.75')=='bothmin-0-0.75')
    print('Gray count parity',flush=True)
    ids=ORDER[:100]+NEW
    assert len(set(ids))==160
    rgb=[np.concatenate([a,b]) for a,b in zip(bank[:2],features(ids)[:2])]
    cues=measurements(np.concatenate([np.load(ROOT/'cue39.npy')[60:100],np.load(ROOT/'cue41.npy')]),'top')
    q,h,rec,blank,_=records(ids[60:],cues)
    assert not blank.any()
    def report(method,s):
        assert np.isfinite(s).all()
        t=boundary([s[:,:,i:i+20,i:i+20] for i in (0,20)],.005,False)
        if method=='hybrid-orthogonal':
            assert abs(T-t)<1e-6
        evaluate('RGB',method,t,s[:,:,40:,40:])
        print(method,t,flush=True)
    report('hybrid-orthogonal',np.stack([m for _,m in matcher(q,h,rec,cues,blank)]).astype(float))
    for file,data,keys in [('validation41',rows[-180:],'group split angle correct wrong false_accept'),
                           ('validation41-pairs',pairs,'angle query other correct direct_false')]:
        def extract(x):return [[int(r[k]) for k in keys.split()] for r in x]
        assert extract(read(file))==extract(data)
    for method in ['hamming','independent','pq']:
        q,g=codec(rgb,114,method,False)
        report(method,scores(q[114:],g[114:],method))
        if method!='hamming':
            q,g=codec(rgb,114,method,True)
            report('hybrid-'+method,hybrid_rgb(q,g,h,rec,cues,blank))
    assert len(rows)==1800 and len(pairs)==1440
    save('matched43',rows)
    save('matched43-pairs',pairs)

if __name__=='__main__':
    with aloi.threadpool_limits(1):run()
