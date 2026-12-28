"""Freeze calibration before validation. Validation uses saved query inputs only."""
import csv,hashlib,sys,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from calibration import stats,counts,fit,save
from quarter_profile import read,ROOT,BASE
from record64 import encode,compare

METHODS=['log-base','neural512']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subset(d,i):
    return {k:d[k][i] for k in ('low','sig','lab')}


def raw(d):
    return {k:d[k].reshape(-1,3,d[k].shape[-1]) for k in ('low','sig','lab')}


def train(name,aux):
    from quarter_rich import pairs
    from quarter_profile import pair_features,train_model
    if name=='log-base':
        def inputs(z):
            return pairs(raw(aux),raw(z),'base',precise=True)[0]
        widths=(256,128)
    else:
        def inputs(z):
            return pair_features(aux,z,'low','512',precise=True)
        widths=(320,192)
    pipe=train_model(inputs(aux))
    scaler,clf=pipe.steps[0][1],pipe.steps[1][1]
    model=dict(mean=scaler.mean_,scale=scaler.scale_,weights=clf.coef_[0],offset=clf.intercept_[0])
    for k,width in zip(['low','sig'],widths):
        model[k+'_mean']=aux[k].mean(0)
        model[k+'_proj']=np.random.default_rng(2026).normal(size=(aux[k].shape[1],width)).astype('f')
    for split in ['dev','cal']:
        d=read(split)
        q=subset(d,np.arange(len(d['lab']))%3!=0)
        blob=encode(model,subset(d,slice(None,None,3)))
        s,x=compare(model,blob,q)
        ref=inputs(d)
        pred=pipe.decision_function(ref.reshape(-1,ref.shape[-1])).reshape(s.shape)
        print('feature/logit delta',np.max(abs(x-ref)),np.max(abs(pred-s))); assert np.max(abs(x-ref))<1e-5 and np.max(abs(pred-s))<1e-5
        assert np.array_equal(pred.argmax(1),s.argmax(1))
        perm=np.frombuffer(blob,'u1').reshape(-1,64)[::-1].tobytes()
        print('permutation delta',np.max(abs(compare(model,perm,q)[0]-s[:,::-1])),flush=True); assert np.max(abs(compare(model,perm,q)[0]-s[:,::-1]))<1e-5
    return model


def manifest_check():
    seen=set()
    hashes=set()
    for name,count in [('fit',128),('dev',22),('cal',88),('known',66),('absent',300)]:
        path=BASE/('local-training.csv' if name=='fit' else 'abo-chairs.csv' if name=='dev' else 'quarter-'+name+'.csv')
        rows=[r for r in csv.DictReader(path.open(encoding='utf-8-sig')) if r.get('dataset','chairs')=='chairs']
        ids=set(r.get('spin',r.get('key')) for r in rows)
        digests=set(r.get('sha',r.get('sha256')) for r in rows)
        assert len(ids)==count and not ids&seen and not hashes&digests
        seen.update(ids)
        hashes.update(digests)
        if name in ('cal','known','absent'):
            assert digest(path)==digest(Path('abo')/path.name)
            n=100 if name=='absent' else 22
            for i,r in enumerate(rows):
                assert int(r['panel'])==i//(3*n)
                assert int(r['direction'])==[90,270][(i//3)%2]
                assert int(r['degrees'])==[0,90,270][i%3]


def panels(model,name,stage):
    data=read(stage)
    m=4 if stage=='cal' else 3
    if stage=='cal':
        unknown=data
    else:
        unknown=read('absent')
    for j in range(m):
        offset=j*66
        blob=encode(model,subset(data,slice(offset,offset+66,3)))
        assert len(blob)==1408
        (ROOT/f'{stage}-{name}-{j}.bin').write_bytes(blob)
        ix=offset+np.flatnonzero(np.arange(66)%3!=0)
        count=22 if stage=='cal' else 100
        group=(j+1)%4 if stage=='cal' else j
        ui=3*(group*count+np.arange(count))+1+np.arange(count)%2
        q={k:np.concatenate((data[k][ix],unknown[k][ui])) for k in ['low','sig','lab']}
        np.savez(ROOT/f'{stage}-queries-{j}.npz',**q)


def matrices(model,name,stage):
    for j in range(4 if stage=='cal' else 3):
        blob=(ROOT/f'{stage}-{name}-{j}.bin').read_bytes()
        assert len(blob)==1408
        with np.load(ROOT/f'{stage}-queries-{j}.npz') as q:
            score=compare(model,blob,q)[0]
        yield score[:44],score[44:]


def measurements(mats):
    k,u=map(np.vstack,zip(*mats))
    truth=np.tile(np.repeat(np.arange(22),2),len(mats))
    pairs=np.r_[k[truth[:,None]!=np.arange(22)],u.ravel()]
    return stats(k,truth),stats(u,-1),pairs


def report(mats,t,g):
    data=measurements(mats)
    r=counts(data,'joint',t,g)
    k,u,_=data
    ok=(k[0]>=t)&(k[1]>=g)&k[3]
    return dict(rank1=int(k[3].sum()),both=int(ok.reshape(-1,2).all(1).sum()),
                plus=int(ok[::2].sum()),minus=int(ok[1::2].sum()),absent=len(u[0]),**r)


def calibrate():
    manifest_check()
    out=[]
    for method in METHODS:
        model=train(method,read('fit'))
        path=ROOT/(method+'.npz')
        np.savez(path,**model)
        panels(model,method,'cal')
        mats=list(matrices(model,method,'cal'))
        cut,gap=fit(measurements(mats),'joint')
        r=report(mats,cut,gap)
        assert r['unknown']==0 and r['false_pairs']<=56 and r['pairs']==5632
        row=dict(method=method,cutoff=cut,gap=gap,sha=digest(path),**r)
        print(row,flush=True)
        out.append(row)
    save(ROOT/'quarter-lock.csv',out)


def pack():
    manifest_check()
    for r in csv.DictReader((BASE/'quarter-lock.csv').open()):
        path=ROOT/(r['method']+'.npz')
        assert digest(path)==r['sha']
        with np.load(path) as model:
            panels(model,r['method'],'known')


def validate():
    rows=[]
    for r in csv.DictReader((BASE/'quarter-lock.csv').open()):
        method=r['method']
        path=ROOT/(method+'.npz')
        assert digest(path)==r['sha']
        with np.load(path) as model:
            mats=list(matrices(model,method,'known'))
        for i,part in enumerate([[m] for m in mats]+[mats]):
            result=report(part,float(r['cutoff']),float(r['gap']))
            rows.append(dict(method=method,panel=i+1 if i<3 else 'pooled',**result))
        assert result['pairs']==9372 and result['absent']==300 and result['probes']==132
        print(method,result)
    save(ROOT/'quarter-validation.csv',rows)


if __name__=='__main__':
    with threadpool_limits(2):
        {'calibrate':calibrate,'pack':pack,'validate':validate}[sys.argv[1]]()
