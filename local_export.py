"""Reproduce ABO fitted heads locally and verify predictions against published counts."""
from local_eval import ROOT,load,unit,patches,train,summarize
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import csv
import torch


def export(ds,n):
    out = ROOT/'heads'
    out.mkdir(exist_ok=True)
    with Path(__file__).with_name('local-training.csv').open() as f:
        aux = [r for r in csv.DictReader(f) if r['dataset']==ds]
    with Path(__file__).with_name('local-scores.csv').open() as f:
        scores = [r for r in csv.DictReader(f) if r['dataset']==ds and r['policy']!='frozen']
    fit,data = load('train-'+ds),load(ds)
    with np.load(Path('learned_cache')/(ds+'.npz')) as z:
        data['groups'] = z['groups']
        assert np.array_equal(data['sha'],z['sha'])
    assert [r['sha'] for r in aux]==fit['sha'].tolist()
    labels = np.array([int(r['index']) for r in aux]).reshape(128,-1)
    gm = unit(fit['global_x']).mean(0)
    lm = patches(fit['patch']).mean(0)
    np.savez(out/(ds+'-preprocess.npz'),gm=gm,lm=lm)
    for r in scores:
        def inputs(d):
            g = unit(unit(d['global_x'])-gm)
            l = unit(unit(patches(d['patch'])-lm).reshape(len(g),-1))
            return g if r['feature']=='global' else np.hstack([np.sqrt(.75)*g,.5*l]).astype('f')
        path = out/('-'.join([ds,r['feature'],r['policy'],r['seed']])+'.npz')
        x,y = [torch.as_tensor(inputs(d),device='cuda') for d in [fit,data]]
        z,_ = train(x,y,labels,ds,int(r['seed']),r['policy']=='hard',export=path)
        with np.load(path) as h:
            u,v = [torch.as_tensor(h[k],device='cuda') for k in ['u','v']]
            recovered = torch.nn.functional.normalize(y+(y@v.T)@u.T,dim=1).cpu().numpy()
        assert np.allclose(z,recovered,atol=1e-6)
        result = summarize(ds,n,data,[recovered[n:]@recovered[:n].T],{},[])
        assert all(int(r[k])==value for k,value in result.items())
    print(ds,len(scores),'models reloaded and verified',flush=True)


if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(2):
        export('chairs',22)
        export('sneakers',60)
