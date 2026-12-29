"""From CameraLab after rug_domain_extract."""
from rug_domain_extract import DOMAINS,CATS,SIZES,sources,verify,threadpool_limits,np,table
from rug_planar import pairs,scores,ROOT,save
from collections import defaultdict


def panels(domain):
    if domain=='chair':
        yield 0,0,np.arange(88).reshape(22,4),[('first',1)]
    elif domain=='sneaker':
        for j in (1,4):
            yield 0,j,5*np.arange(60)[:,None]+[0,j,2,3],[('first',1),('rolling',60)]
    elif domain=='vehicle':
        for j in range(0,300,22):
            yield 0,j,((j+np.arange(22))%300)[:,None]+[0,300,0,600],[('blocks',1)]
    else:
        for fold,ix in enumerate(np.array_split(np.arange(sum(v[domain] for v in SIZES)),2)):
            assert len(ix)==SIZES[fold][domain]
            for j in range(4):
                yield fold,45*j,8*ix[:,None]+(j+2*np.arange(4))%8,[('first',1),('rolling',len(ix))]


def run(domain,source,models):
    with np.load(ROOT/('rug-plane-'+domain+'.npz')) as z:
        assert np.array_equal(z['sha'],[r['sha256'] for r in source])
        data={k:z[k].astype(float) for k in ['low','sig','grid']}
    for fold,start,ix,scopes in panels(domain):
        for i,(name,model) in enumerate(zip(['box','quad'],models)):
            # pairs selects positions 0,2,4,6 with start zero. Odd positions are never used.
            tmp={k:v[ix.repeat(2,axis=1).ravel(),i] for k,v in data.items()}
            fields,_=pairs(tmp,model,0)
            s,m,c,right,probe=scores(fields@model['w']+model['b'],0)
            t,h=model['gates']
            ok=(s.max(2)>=t)&(c>=h)&np.isfinite(c)
            win=s.argmax(2)
            col=np.broadcast_to(np.arange(2*len(ix)),ok.shape)
            valid=np.ones_like(ok)
            if domain=='sneaker' and start==4:
                valid=col%2==0
            known,absent=valid&(col<44),valid&(col>=44)
            if domain=='vehicle':
                valid=col//2+start<300
                known,absent=valid&(col%2==0),valid&(col%2==1)
            truth=known&(win==col//2)&np.isfinite(c)
            assert np.array_equal(truth[:,:44],right&known[:,:44])
            nonmate=absent[...,None]|(known[...,None]&(col[...,None]//2!=np.arange(22)))
            if domain!='vehicle':
                assert np.array_equal(nonmate,m&valid[...,None])
            hit,err=ok&truth,ok&absent
            if not i:
                old,bad=hit,err
                check=known,absent,nonmate
            else:
                assert all(np.array_equal(a,b) for a,b in zip(check,(known,absent,nonmate)))
            for scope,n in scopes:
                def count(a):
                    return a[:n].sum()
                assert count(nonmate)==21*count(known)+22*count(absent)
                key=domain,name,scope
                for k in probe[:n][err[:n]]:
                    offenders[key].add((fold,int(k)+(start if domain=='vehicle' else 0)))
                rows.append(dict(domain=domain,method=name,scope=scope,fold=fold,start=start,
                    known=count(known),absent=count(absent),correct=count(hit),unknown=count(err),
                    rank=count(truth),wrong=count(known&ok&~truth),pairs=count(nonmate),
                    false_pairs=count(nonmate&(s>=t)),ties=count(valid&~np.isfinite(c)),
                    gained=count(hit&~old),lost=count(~hit&old),added=count(err&~bad),prevented=count(~err&bad)))


def summary():
    totals=[]
    for domain in DOMAINS:
        for scope in ['first','rolling','blocks']:
            for method in ['box','quad']:
                match=[r for r in rows if (r['domain'],r['scope'],r['method'])==(domain,scope,method)]
                if not match:
                    continue
                def total(k):
                    return sum(r[k] for r in match)
                orig=table('category-drop') if domain in CATS else table('blend-domains')
                if domain in CATS:
                    ref=[r for r in orig if r['category']==domain and r['arm']=='excluded'
                         and r['scope']==('all' if scope=='rolling' else 'first')]
                else:
                    ref=[r for r in orig if r['domain']==domain and r['scope']==scope and r['fold']=='0']
                assert ref and all(total(k)==sum(int(r[k]) for r in ref) for k in ['known','absent','pairs'])
                v={k:total(k) for k in list(match[0])[5:]}
                if method=='box':
                    base=v
                else:
                    assert v['correct']-base['correct']==v['gained']-v['lost']
                    assert v['unknown']-base['unknown']==v['added']-v['prevented']
                totals.append(dict(domain=domain,scope=scope,method=method,**v,
                    offenders=len(offenders[domain,method,scope])))
    save(ROOT/'rug-domains.csv',totals)
    save(ROOT/'rug-domains-detail.csv',rows)


if __name__=='__main__':
    rows,offenders=[],defaultdict(set)
    with threadpool_limits(1):
        models=verify()
        for domain,source in sources().items():
            run(domain,source,models)
        summary()
