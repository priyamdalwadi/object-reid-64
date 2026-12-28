"""Frozen local retrieval and matched hard-negative tests. No compression."""
from pathlib import Path
import csv
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from learned_eval import summarize,save,unit
from learned_codecs import whiten
from local_train import train

ROOT = Path('local_cache')
BASE = Path('learned_cache')


def load(name):
    with np.load(ROOT/(name+'.npz')) as z:
        return {k:z[k] for k in z.files}


def patches(raw):
    return raw.reshape(len(raw),4,2,4,2,384).mean((2,4)).reshape(len(raw),16,384)


def mutual(x,n):
    x = F.normalize(torch.as_tensor(x.reshape(len(x),64,384),device='cuda'),dim=2)
    g = x[:n].reshape(-1,384)
    result = []
    for q in x[n:].split(8):
        sims = (q.reshape(-1,384)@g.T).view(len(q),64,n,64).transpose(1,2)
        val,match = sims.max(3)
        reverse = sims.argmax(2)
        valid = reverse.gather(2,match)==torch.arange(64,device='cuda')
        hits = val.masked_fill(~valid,-torch.inf).topk(8,dim=2).values
        result.append(torch.where(torch.isfinite(hits),hits,0).mean(2).cpu().numpy())
    return np.vstack(result)


def run(ds,n):
    iscar = ds=='vehicles'
    fit = load('vehiclefit' if iscar else 'train-'+ds)
    data = load(ds)
    assert not set(fit['sha'])&set(data['sha'])
    with np.load(BASE/(ds+'.npz')) as ref:
        data['groups'] = ref['groups']
        assert np.array_equal(ref['sha'],data['sha'])
    if iscar:
        with np.load(BASE/'vehiclefit.npz') as z:
            assert np.array_equal(z['sha'],fit['sha'])
            keys,labels = z['groups'],z['labels']
    else:
        with Path(__file__).with_name('local-training.csv').open() as f:
            aux = [r for r in csv.DictReader(f) if r['dataset']==ds]
        assert [r['sha'] for r in aux]==fit['sha'].tolist()
        keys = np.array([r['key'] for r in aux])
        labels = np.array([int(r['index']) for r in aux])
        assert not set(keys)&set(data['groups'])
    count = len(np.unique(keys))
    assert (keys.reshape(count,-1)==keys.reshape(count,-1)[:,:1]).all()
    rows,gates,logs = [],[],[]
    def chunks(x):
        return np.split(x,2 if iscar else 1)
    def add(kind,policy,seed,mats,size,head=0):
        meta = dict(dataset=ds,feature=kind,policy=policy,seed=seed,bytes=size,head_bytes=head)
        r = summarize(ds,n,data,mats,meta,gates)
        rows.append(r)
        print(ds,kind,policy,seed,r['rank1'],r['correct'],r['unknown_accept'],flush=True)
    def cos(x):
        return [a[n:]@a[:n].T for a in chunks(x)]
    raw,obs = [unit(z['global_x']) for z in (fit,data)]
    add('raw','frozen','',cos(obs),obs.shape[1]*4)
    mean,w = whiten(raw,keys,labels)
    add('whiten','frozen','',cos(unit((obs-mean)@w)),obs.shape[1]*4)
    a,b = patches(fit['patch']),patches(data['patch'])
    gm,lm = raw.mean(0),a.mean(0)
    gx,gy = unit(raw-gm),unit(obs-gm)
    lx,ly = [unit((unit(x-lm)).reshape(len(x),-1)) for x in (a,b)]
    add('spatial','frozen','',cos(ly),ly.shape[1]*4)
    local = [mutual(x,n) for x in chunks(data['patch'])]
    size = data['patch'][0].nbytes
    add('mutual','frozen','',local,size)
    add('mutual-fusion','frozen','',[.75*g+.25*l for g,l in zip(cos(gy),local)],size+gy.shape[1]*4)
    def fuse(g,l):
        return np.hstack([np.sqrt(.75)*g,.5*l]).astype('f')
    for name,x,y in [('global',gx,gy),('fused',fuse(gx,lx),fuse(gy,ly))]:
        d = x.shape[1]
        add(name,'frozen','',cos(y),4*d)
        tx,ty = [torch.as_tensor(z,device='cuda') for z in (x,y)]
        for seed in [2026,2027,2028]:
            for policy in ['random','hard']:
                result,log = train(tx,ty,labels.reshape(count,-1),ds,seed,policy=='hard')
                add(name,policy,seed,cos(result),4*d,2*d*64*4)
                logs.append(dict(dataset=ds,feature=name,policy=policy,seed=seed,**log))
    return rows,gates,logs


if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(2):
        totals = [[],[],[]]
        for ds,n in [('chairs',22),('sneakers',60),('vehicles',300)]:
            for part,results,name in zip(totals,run(ds,n),('scores','gates','training')):
                part.extend(results)
                save(ROOT/('local-'+name+'.csv'),part)
