"""Chair-only development study, independent of the untouched additional families."""
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from local_eval import unit,load,patches,ROOT,BASE
from calibration import trials,test,fit,counts,save
from pairwise import oracle
from learned_codecs import learn_pq,reconstruct


def transform(data,kind,seed):
    with np.load(ROOT/'heads/chairs-preprocess.npz') as h:
        x=unit(unit(data['global_x'])-h['gm'])
        if kind=='fused':
            l=unit(unit(patches(data['patch'])-h['lm']).reshape(len(x),-1))
            x=np.hstack([np.sqrt(.75)*x,.5*l]).astype('f')
    if seed:
        with np.load(ROOT/f'heads/chairs-{kind}-hard-{seed}.npz') as h:
            x=unit(x+(x@h['v'].T)@h['u'].T)
    return x


def scores(train,g,q,transfer):
    bank=train.reshape(128,4,-1)
    front=bank[:,0]
    views=bank[:,[1,3]].reshape(256,-1)
    if transfer:
        x=unit(views-views.mean(0))
        y=unit(front-front.mean(0))
        b=np.linalg.solve(x@x.T+np.eye(len(x),dtype='f'),y.repeat(2,axis=0)-x)
        q=unit(q-views.mean(0))
        q=unit(q+(q@x.T)@b)
        g=unit(g-front.mean(0))
        front=y
    yield 'float',q@g.T,g.shape[1]*4
    p=np.random.default_rng(2026).normal(size=(g.shape[1],512)).astype('f')
    code=np.packbits(g@p>=0,axis=1)
    assert code.nbytes==len(g)*64
    signs=np.unpackbits(code,axis=1).astype('f')*2-1
    yield 'random',unit(q@p)@signs.T/np.sqrt(512),64
    c=front.mean(0)
    codebook=learn_pq(front-c)
    decoded=reconstruct(g-c,codebook)
    z=q-c
    yield 'PQ',2*z@decoded.T-(z*z).sum(1)[:,None]-(decoded*decoded).sum(1),64
    if transfer:
        return
    anchors=unit(bank.mean(1))
    mat=train@anchors.T
    mask=np.repeat(np.eye(128,dtype=bool),4,axis=0)
    nonself=mat.T[~mask.T].reshape(128,-1)
    mu,sd=nonself.mean(1),nonself.std(1).clip(1e-6)
    a,b=[((z@anchors.T-mu)/sd).clip(-3,3) for z in [g,q]]
    yield 'relative-float',unit(b)@unit(a).T,512
    idx=np.rint((a+3)*2.5).astype(np.uint8)
    encoded=(idx[:,::2]<<4)|idx[:,1::2]
    assert encoded.nbytes==len(g)*64
    unpacked=np.stack([encoded>>4,encoded&15],2).reshape(len(g),128)
    assert np.array_equal(idx,unpacked)
    yield 'relative',unit(b)@unit(unpacked.astype('f')*.4-3).T,64


def run():
    data,train=load('chairs'),load('train-chairs')
    with np.load(BASE/'chairs.npz') as z:
        ids=z['groups']
        assert np.array_equal(z['sha'],data['sha'])
    with Path(__file__).with_name('folds-chairs.csv').open() as f:
        folds={r['id']:int(r['fold']) for r in csv.DictReader(f)}
    truth=np.repeat(np.arange(22),2)
    group=np.array([folds[k] for k in ids])[truth]
    results=[]
    for kind in ['global','fused']:
        for seed in [0,2026,2027,2028]:
            aux=transform(train,kind,seed)
            z=transform(data,kind,seed)
            for transfer in [False,True]:
                for method,s,size in scores(aux,z[:22],z[22:],transfer):
                    s=s.astype(float)
                    _,rows=test('chairs',1,ids,s,truth,rules=('raw','joint'))
                    all_data=trials(s,truth)
                    upper=counts(all_data,'raw',*fit(all_data,'raw'))['correct']
                    pooled=oracle([trials(s[group==j],truth[group==j]) for j in range(5)])
                    assert upper<=pooled<=all_data[0][3].sum()
                    for row in rows:
                        if row['unknown']==0 and row['false_pairs']<=9:
                            assert row['correct']<=pooled
                        results.append(dict(feature=kind,seed=seed,transfer=transfer,method=method,
                            record_bytes=size,rank=int(all_data[0][3].sum()),oracle_raw=upper,
                            oracle_folds=pooled,**{k:row[k] for k in ['rule','correct','wrong_id','unknown','false_pairs']}))
    save(ROOT/'quarter-results.csv',results)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
