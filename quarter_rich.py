"""Auxiliary cross-fitted rejection and nested 64-byte layouts."""
import os
os.environ['USE_TF']='0'
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from quarter_extract import manifest,crop,ROOT as IMAGES,hashlib
from quarter_profile import ROOT,read,unit,metrics,save,StandardScaler,LogisticRegression
from calibration import floor_for,counts,trials

LAYOUTS={'base':(256,128,[]),'short':(160,96,[0,1,2,3]),
         'quantiles':(80,48,list(range(6))),'contrast':(80,48,[0,1,2,3,6,7]),
         'profile':(0,0,list(range(8)))}


def source(name):
    d=read(name)
    rich=[]
    for i,(key,deg,file,digest) in enumerate(manifest(name)):
        assert key==d['ids'][i//3] and deg==[0,90,270][i%3]
        raw=(IMAGES/file).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        rich.append(crop(cv2.imdecode(np.frombuffer(raw,np.uint8),1),True))
    return {k:v.reshape(len(d['ids']),3,-1) for k,v in dict(low=d['low'],sig=d['sig'],
            rich=np.stack(rich),lab=d['lab']).items()}


def subset(d,idx):
    return {k:v[idx] for k,v in d.items()}


def pairs(fit,d,mode,robust=False,precise=False):
    a,b,select=LAYOUTS[mode]
    fields=[]
    components=[]
    for name,width,full in [('low',a,256),('sig',b,128)]:
        if not width:
            continue
        x=unit(d[name]-fit[name].mean((0,1)))
        p=np.random.default_rng(2026).normal(size=(x.shape[-1],full)).astype('f')[:,:width]
        g=np.packbits(x[:,0]@p>=0,axis=1)
        fields.append(g)
        q=unit(x[:,1:].reshape(-1,x.shape[-1])@p)
        signs=np.unpackbits(g,axis=1).astype('f')*2-1
        if precise:
            q=q.astype(float)
            signs=signs.astype(float)
        components.append(q@signs.T/np.sqrt(width))
    n=len(d['lab'])
    v=d['rich'].reshape(n,3,8,8)[:,:,:,select] if select else d['lab'].reshape(n,3,4,4)
    fields.append(v[:,0].reshape(n,-1))
    code=np.hstack(fields)
    assert code.dtype==np.uint8 and code.nbytes==64*n
    g=code[:,(a+b)//8:].reshape(n,*v.shape[2:])
    q=v[:,1:].reshape(2*n,*v.shape[2:])
    valid=(q[:,None,:,0]>0)&(g[None,:,:,0]>0)
    distance=np.abs(q[:,None].astype(float)-g[None,:])
    if robust:
        k=len(fit['lab'])
        u=fit['rich'].reshape(k,3,8,8)[:,:,:,select] if select else fit['lab'].reshape(k,3,4,4)
        delta=np.abs(u[:,1:].astype(float)-u[:,:1])
        mask=(u[:,1:,:,0]>0)&(u[:,:1,:,0]>0)
        distance/=np.maximum(1,np.median(delta[mask],axis=0))
    diff=np.log1p(distance)
    count=valid.sum(2)
    assert (count>0).all()
    diff[~valid]=np.inf
    avg=np.where(valid[:,:,:,None],diff,0).sum(2)/count[:,:,None]
    ordered=np.sort(diff,axis=2)
    priority=np.mean(components,axis=0) if components else -avg[:,:,0]
    for arr in [avg,*[np.take_along_axis(ordered,((count-1)*q).round().astype(int)[:,:,None,None],axis=2)[:,:,0] for q in [.5,.75]]]:
        components.extend(np.moveaxis(arr,2,0))
    components.append(valid.mean(2))
    return np.stack(components,-1),priority


def train(fit,mode,hard,robust=False):
    x,h=pairs(fit,fit,mode,robust)
    n=x.shape[1]
    mask=np.arange(n)[:,None].repeat(2,axis=0)==np.arange(n)
    w=np.ones_like(h)
    if hard:
        best=np.where(mask,-np.inf,h).argmax(1)
        w[~mask]=(n-1)/(2*(n-2))
        w[np.arange(2*n),best]=(n-1)/2
    flat=x.reshape(2*n*n,-1)
    scale=StandardScaler().fit(flat)
    clf=LogisticRegression(C=1,class_weight='balanced',max_iter=2000)
    clf.fit(scale.transform(flat),mask.ravel(),sample_weight=w.ravel())
    def predict(d):
        v,_=pairs(fit,d,mode,robust)
        return clf.decision_function(scale.transform(v.reshape(-1,v.shape[-1]))).reshape(v.shape[:2])
    return predict


def cv(fit,run):
    blocks=[]
    for ix in np.split(np.arange(128),4):
        other=np.setdiff1d(np.arange(128),ix)
        s=run(subset(fit,other))(subset(fit,ix))
        j=np.repeat(np.arange(32),2)
        blocks.append(s[np.arange(64)[:,None],(j[:,None]+np.arange(1,23))%32])
    u=np.vstack(blocks)
    return max(floor_for(u.max(1),len(u)),floor_for(u.ravel(),u.size))


def run():
    cv2.setNumThreads(1)
    fit,dev=source('fit'),source('dev')
    ids=read('dev')['ids']
    rows=[]
    for mode in LAYOUTS:
        for hard in (False,True):
            build=lambda x:train(x,mode,hard)
            cutoff=cv(fit,build)
            s=build(fit)(dev)
            r=next(metrics(ids,s))
            observed=counts(trials(s,np.repeat(np.arange(22),2)),'raw',cutoff,0)
            row=dict(mode=mode,hard=hard,cutoff=cutoff,rank=r['rank'],oracle_raw=r['oracle_raw'],
                     oracle_folds=r['oracle_folds'],**observed)
            rows.append(row)
            print(mode,hard,*[row[k] for k in ['rank','oracle_raw','oracle_folds','correct','unknown','false_pairs']])
    save(ROOT/'rich.csv',rows)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
