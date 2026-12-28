"""Paired projection sensitivity on frozen development records."""
from landmark import (np,ROOT,save,threadpool_limits,inputs,make,evaluate,verify)
from rotation import read


def matrices(seed):
    ref=read('log-base')
    out=[]
    for key,width in [('low',256),('sig',128)]:
        proj=ref[key+'_proj']
        assert proj.shape==(768,width)
        p=np.random.default_rng(seed).normal(size=proj.shape).astype('f')
        if seed==2026:
            assert np.array_equal(p,proj)
        out.append((None,None,p))
    return out


def run():
    bank=list(inputs())
    summary=[]
    changes=[]
    for seed in range(2026,2035):
        matrices_for_seed=matrices(seed)
        panels={'full':[],'short':[]}
        for i,c,aux,f,x in bank:
            regenerated=[]
            for j,(a,(_,_,p)) in enumerate(zip(f,matrices_for_seed)):
                w=[160,96][j]
                bits=np.packbits(a['F'][0]@p[:,:w]>=0,axis=1)
                if seed==2026:
                    assert np.array_equal(bits,a['S'][0])
                regenerated.append(dict(F=a['F'],S=(bits,None)))
            for mode in panels:
                # The make helper checks the full scores against its x input.
                target=x.copy()
                if seed!=2026 and mode=='full':
                    for j,(a,(_,_,p)) in enumerate(zip(regenerated,matrices_for_seed)):
                        w=[160,96][j]
                        pquery=a['F'][1]@p[:,:w]
                        q=pquery/np.maximum(1e-12,np.linalg.norm(pquery,axis=1,keepdims=True))
                        b=np.unpackbits(a['S'][0],axis=1).astype(float)*2-1
                        r=(aux[:,24+j].astype(float)-128)/127
                        target[:,:,j]=((q.astype(float)@b.T)/np.sqrt(w)/np.sqrt((1+r)/2).clip(.5)).clip(-1,1)
                y,_=make(aux,regenerated,target,matrices_for_seed,mode)
                panels[mode].append((i,c,y))
        print('seed',seed,flush=True)
        counts={}
        for mode in panels:
            _,out=evaluate(mode,panels[mode])
            if seed==2026:
                verify(out,mode,'landmark-summary.csv')
            counts[mode]=out
            summary.extend(dict(seed=seed,**r) for r in out)
        for a,b in zip(counts['full'],counts['short']):
            assert (a['panel'],a['scope'])==(b['panel'],b['scope'])
            if a['panel']=='pooled':
                d={k:b[k]-a[k] for k in ['correct','rank','unknown','false_pairs','passes']}
                changes.append(dict(seed=seed,scope=a['scope'],**d))
    save(ROOT/'seedwidth-summary.csv',summary)
    save(ROOT/'seedwidth-change.csv',changes)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
