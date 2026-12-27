"""Frozen transfer verifier. Run fit, commit the lock, then run test."""
import csv
import sys
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import aloi
from verify_common import decode
from prepare27 import ORDER,filename

ANGLES=[0,10,20,30,40,50,60,70,90,160,-5,5]
SPLITS=[np.roll(np.arange(20),-4*k)[8:] for k in range(5)]
LOCK=Path('transfer27-lock.json')

def load(ids):
    blocks=[]
    for i in ids:
        with np.load(filename(i)) as d:
            assert d['ids'].tolist()==ORDER[20*i:20*i+20]
            blocks.append([d[k] for k in ('x','y','h','blank')])
    return [np.concatenate(v) for v in zip(*blocks)]

def channels(ids,step):
    x,y,h,blank=load(ids)
    q,g=aloi.encode(x,y)
    aux=np.rint(sum(np.roll(h,-k,axis=1) for k in (0,4,10,14))*(255/4)).astype('uint8')
    payload=np.concatenate([g,aux.reshape(len(g),72,16)],axis=-1).tobytes()
    rec=np.frombuffer(payload,np.uint8).reshape(len(g),72,64)
    assert rec[0,0].nbytes==64
    g=decode(rec[:,:,:48])
    z=rec[:,:,48:].reshape(len(g),72,2,8)
    z=np.sqrt(z/z.sum(-1,keepdims=True))
    u,v=aloi.bank()
    def risk(a,b):
        return (a@b.reshape(648,384).T).reshape(len(g),72,54,12).max(-1)
    qa=risk(q,decode(v))
    ga=risk(g,u)
    j=np.arange(0,72,step)
    def dot(a,b):
        return a.transpose(1,0,2)@b.transpose(1,2,0)
    for d in ANGLES:
        i=(j+d//5)%72
        qv,gv=q[:,i],g[:,j]
        r=qa[:,i].transpose(1,0,2)
        s=ga[:,j].transpose(1,0,2)
        common=np.minimum(r[:,:,None],s[:,None]).max(-1)
        sem=.75*dot(qv,gv)-.3*common
        a=1.5*dot(qv[:,:,:256],gv[:,:,:256])
        b=3*dot(qv[:,:,256:],gv[:,:,256:])
        hist=[]
        for k in range(2):
            c=dot(np.sqrt(h[:,i,k]),z[:,j,k])
            hist.append((1-np.sqrt(np.maximum(0,1-c))).astype('f'))
            sem+=.125*hist[-1]
        cols=[a,b,*hist,common,np.broadcast_to(r.max(-1)[:,:,None],a.shape),
              np.broadcast_to(s.max(-1)[:,None],a.shape)]
        features=cols.copy()
        for m,n in combinations(cols,2):
            features.extend((m*n,abs(m-n)))
        yield d,np.stack(features,-1),sem,blank[:,i].T

def fit():
    samples=[]
    weights=[]
    labels=[]
    for d,f,score,blank in channels(range(3),6):
        same=np.broadcast_to(np.eye(60,dtype=bool),score.shape)
        hard=np.argsort(np.where(same,-np.inf,score),-1)[...,-5:]
        w=np.full(score.shape,.5/54)
        np.put_along_axis(w,hard,.1,axis=-1)
        w[same]=1
        samples.append(f[~blank].reshape(-1,f.shape[-1]))
        weights.append(w[~blank].ravel())
        labels.append(same[~blank].ravel())
    x=np.concatenate(samples).astype(float)
    y=np.concatenate(labels)
    w=np.concatenate(weights)
    scaler=StandardScaler().fit(x)
    clf=LogisticRegression(max_iter=1500,C=1).fit(scaler.transform(x),y,sample_weight=w/w.mean())
    assert clf.n_iter_[0]<1500
    coef=clf.coef_[0]/scaler.scale_
    return dict(coef=coef.tolist(),bias=float(clf.intercept_[0]-scaler.mean_@coef))

def score_block(i,model):
    for d,f,original,blank in channels([i],1):
        learned=f@np.array(model['coef'])+model['bias']
        for v in (original,learned):
            assert np.isfinite(v).all()
            v[blank]=-np.inf
        yield d,original.astype(float),learned

A,B=np.array(list(combinations(range(12),2))).T
C=np.array([[k for k in range(12) if k not in (i,j)] for i,j in zip(A,B)]).T

def decisions(s,ids):
    x=s[:,ids][:,:,ids]
    t=np.r_[x[:,A,A],x[:,B,B]]
    r=np.r_[x[:,A,B],x[:,B,A]]
    a,b=x[:,C,A],x[:,C,B]
    absent=np.where(a==b,-np.inf,np.maximum(a,b)).ravel()
    assert t.size==9504 and absent.size==47520
    return np.where(t>r,t,-np.inf),np.where(r>t,r,-np.inf),absent

def calibrate():
    assert not LOCK.exists(),'Already locked'
    model=fit()
    cuts=[-np.inf,-np.inf]
    for i in [3,4]:
        for d,orig,lr in score_block(i,model):
            for j,s in enumerate([orig,lr]):
                for ids in SPLITS:
                    neg=decisions(s,ids)[2]
                    k=int(np.ceil(len(neg)*.009))
                    t=np.partition(neg,-k)[-k]
                    assert (neg>t).mean()<.009
                    cuts[j]=max(cuts[j],np.nextafter(t,np.inf))
    model.update(original=aloi.T,recalibrated=cuts[0],learned=cuts[1],ids=ORDER)
    print(cuts)
    LOCK.write_text(json.dumps(model,indent=2)+'\n',encoding='utf8')

def test():
    m=json.loads(LOCK.read_text())
    assert m['ids']==ORDER
    rows=[]
    stats={}
    for i in range(8):
        with np.load(filename(i)) as data:
            stats[i]=dict(fallback=int(data['fallback'].sum()),blank=int(data['blank'].sum()),
                frontal_warnings=int(data['warnings']),by_split=[int(data['fallback'][s].sum()) for s in SPLITS])
    for i in [5,6,7]:
        for d,orig,lr in score_block(i,m):
            for name,s in [('original',orig),('recalibrated',orig),('learned',lr)]:
                for split,ids in enumerate(SPLITS):
                    counts=[int((z>=m[name]).sum()) for z in decisions(s,ids)]
                    rows.append([i,name,d,split,*counts])
    assert len(rows)==540
    with open('transfer27.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['block','method','angle','split','correct','wrong','false_accept'])
        w.writerows(rows)
    summary=[]
    for i in [5,6,7]:
        for name in ['original','recalibrated','learned']:
            x=np.array([r[4:] for r in rows if r[:2]==[i,name]]).reshape(12,5,3)
            recall=x[:,:,0].mean(1)/9504
            wrong=x[:,:,1].max()/9504
            far=x[:,:,2].max()/47520
            passed=all([recall[9]>=.85,wrong<.01,far<.01,recall[:8].mean()>=.8875,
                        recall[0]>=.98,recall[8]>=.512,recall[10:].mean()>=.8123])
            summary.append(dict(group=i,method=name,recall=recall[9],worst=x[9,:,0].min()/9504,
                wrong=wrong,far=far,prior=recall[:8].mean(),passed=passed))
            print(i,name,np.round([recall[9],wrong,far,recall[:8].mean()],5),passed)
    Path('transfer27-summary.json').write_text(json.dumps(dict(inputs=stats,results=summary),indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    with aloi.threadpool_limits(1):
        {'fit':calibrate,'test':test}[sys.argv[1]]()
