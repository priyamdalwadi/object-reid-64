"""Second reviewed NiVe sampling study. No camera metadata in inference."""
import csv
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from local_eval import ROOT,BASE,load,patches,train,unit,whiten,save
from vehicle_nive import evaluate


def run():
    fit = load('vehiclefit')
    data = load('vehicles')
    with np.load(BASE/'vehiclefit.npz') as z:
        assert np.array_equal(z['sha'],fit['sha'])
        keys,labels = z['groups'],z['labels']
    assert not set(fit['sha'])&set(data['sha'])
    raw,obs = [unit(z['global_x']) for z in (fit,data)]
    gm,w = whiten(raw,keys,labels)
    a,b = patches(fit['patch']),patches(data['patch'])
    lm = a.mean(0)
    lx,ly = [unit(unit(t-lm).reshape(len(t),-1)) for t in (a,b)]
    out = ROOT/'heads'
    out.mkdir(exist_ok=True)
    np.savez(out/'vehicle-preprocess.npz',gm=gm,w=w,lm=lm)
    rows,logs = [],[]
    with (ROOT/'local-scores.csv').open() as f:
        baseline = {(r['feature'],r['policy'],r['seed']):r for r in csv.DictReader(f) if r['dataset']=='vehicles'}
    def assess(z,scope,policy,seed):
        meta = dict(adaptation=adaptation,feature=feature,scope=scope,policy=policy,seed=seed)
        cal,test = [part[300:]@part[:300].T for part in np.split(z,2)]
        threshold = evaluate('raw',cal,300)['cutoff']
        result = evaluate('raw',test,300,threshold)
        result.pop('method')
        result['record_bytes'] = 4*z.shape[1]
        if adaptation=='center' and scope in ('positive','none'):
            prev = baseline[feature,policy,str(seed)]
            assert all(int(prev[k])==result[k] for k in ['correct','wrong','false_pairs','rank1'])
            assert int(prev['unknown_accept'])==result['false_accept']
        rows.append(dict(**meta,**result))
        return meta
    for adaptation in ['center','whiten']:
        def global_x(x):
            return unit(x-gm) if adaptation=='center' else unit((x-gm)@w)
        for feature in ['global','fused']:
            def combine(x,l):
                g = global_x(x)
                return g if feature=='global' else np.hstack([np.sqrt(.75)*g,.5*l]).astype('f')
            a,b = combine(raw,lx),combine(obs,ly)
            assess(b,'none','frozen','')
            x,y = [torch.as_tensor(t,device='cuda') for t in (a,b)]
            for scope in ['positive','balanced','all']:
                for policy in ['random','hard']:
                    for seed in [2026,2027,2028]:
                        path = out/f'{adaptation}-{feature}-{scope}-{policy}-{seed}.npz'
                        z,log = train(x,y,labels.reshape(103,12),'vehicles',seed,policy=='hard',scope,path)
                        meta = assess(z,scope,policy,seed)
                        logs.append(dict(**meta,**log))
                print(adaptation,feature,scope,[(r['rank1'],r['correct'],r['false_accept']) for r in rows[-3:]],flush=True)
            save(ROOT/'camera-training.csv',logs)
            save(ROOT/'camera-scores.csv',rows)


if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(2):
        run()
