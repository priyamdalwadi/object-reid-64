"""Compare fixed-budget codes using only the auxiliary training gallery for learning."""
import csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from calibration import save,test,trials,fit,counts
from pairwise import oracle
from vehicle_nive import unit

ROOT=Path('quarter_cache')
BASE=Path(__file__).parent


def read(name):
    with np.load(ROOT/(name+'.npz')) as f:
        return dict(f)


def profile(q,g,channels):
    q=q.reshape(len(q),-1,channels).astype(float)
    g=g.reshape(len(g),-1,channels).astype(float)
    ok=(q[:,None,:,0]>0)&(g[None,:,:,0]>0)
    error=np.abs(q[:,None]-g[None])*ok[:,:,:,None]
    valid=ok.sum(2)[:,:,None]
    return [*np.moveaxis(error.sum(2)/np.maximum(1,valid),2,0),
            *np.moveaxis(error.max(2),2,0),ok.mean(2)]


def pair_features(train,data,quality,mode,precise=False):
    fields=[]
    features=[]
    n=len(data['ids'])
    for name,bits in [(quality,320 if mode=='512' else 256),('sig',192 if mode=='512' else 128)]:
        if mode=='appearance':
            continue
        x=unit(data[name]-train[name].mean(0))
        g=x[::3]
        q=x.reshape(n,3,-1)[:,1:].reshape(2*n,-1)
        if mode=='float':
            features.append(q@g.T)
            fields.append(g.copy().view(np.uint8))
            continue
        p=np.random.default_rng(2026).normal(size=(x.shape[1],bits)).astype('f')
        code=np.packbits(g@p>=0,axis=1)
        fields.append(code)
        signs=np.unpackbits(code,axis=1).astype('f')*2-1
        z=unit(q@p)
        if precise:
            z=z.astype(float)
            signs=signs.astype(float)
        features.append(z@signs.T/np.sqrt(bits))
    if mode in ('gray','lab','appearance'):
        key='lab' if mode=='appearance' else mode
        p=data[key].reshape(n,3,16)
        fields.append(p[:,0])
        features+=profile(p[:,1:].reshape(2*n,16),fields[-1],2 if key=='gray' else 4)
    if mode=='384':
        fields.append(np.zeros((n,16),np.uint8))
    if mode=='appearance':
        fields.append(np.zeros((n,48),np.uint8))
    records=np.hstack(fields)
    assert records.dtype==np.uint8 and records.nbytes==n*(6144 if mode=='float' else 64)
    return np.stack(features,axis=-1).astype(float)


def train_model(x):
    y=np.repeat(np.arange(x.shape[1]),2)[:,None]==np.arange(x.shape[1])
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=2000))
    return model.fit(x.reshape(y.size,-1),y.ravel())


def predict(model,x):
    return model.decision_function(x.reshape(-1,x.shape[-1])).reshape(x.shape[:2])


def metrics(ids,s):
    truth=np.arange(len(ids)).repeat(2)
    with (BASE/'folds-chairs.csv').open() as f:
        groups={r['id']:int(r['fold']) for r in csv.DictReader(f)}
    group=np.array([groups[k] for k in ids])[truth]
    full=trials(s,truth)
    maximum=counts(full,'raw',*fit(full,'raw'))['correct']
    pooled=oracle([trials(s[group==j],truth[group==j]) for j in range(5)])
    _,rows=test('chairs',1,ids,s,truth,rules=('raw','joint'))
    for row in rows:
        yield dict(rank=int(full[0][3].sum()),oracle_raw=maximum,oracle_folds=pooled,
                   **{k:row[k] for k in ['rule','correct','wrong_id','unknown','false_pairs']})


def run():
    train,dev=read('fit'),read('dev')
    assert not set(train['ids'])&set(dev['ids'])
    rows=[]
    for quality in ['low','high']:
        for mode in ['float','512','384','gray','lab','appearance']:
            if quality=='low' and mode=='appearance':
                continue
            model=train_model(pair_features(train,train,quality,mode))
            scores=predict(model,pair_features(train,dev,quality,mode))
            for r in metrics(dev['ids'],scores):
                rows.append(dict(quality=quality,mode=mode,**r))
    save(ROOT/'foreground.csv',rows)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
