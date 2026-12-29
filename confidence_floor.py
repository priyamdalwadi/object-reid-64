"""Cross independent raw floors with fixed gallery confidence rules."""
from winner_trust import (np,BASE,ROOT,csv,setup,gate,confidence,save,threadpool_limits)
from query_warp import measurements


def choose(rows):
    eligible=[]
    for j,name in enumerate(('original','winner','both','blend')):
        for limit in (1647,823,411,205):
            def group(scope):
                return [r for r in rows if r['arm']==name and r['limit']==limit and r['scope']==scope]
            def passes(part):
                agg=lambda key:sum(r[key] for r in part)
                return (100*agg('correct')>=85*agg('known') and 100*agg('unknown')<agg('absent')
                        and 100*agg('false_pairs')<agg('pairs'))
            a=group('all')
            if not (passes(a) and passes(group('first'))):
                continue
            risk=max(max(0,r['unknown']/r['absent']-.01,r['false_pairs']/r['pairs']-.01) for r in a)
            hits=[r['correct'] for r in a]
            lowest=min(np.mean(hits[:3]),*hits[3:])
            eligible.append((risk,-lowest,-sum(hits),sum(r['ever'] for r in a),j,limit,name))
    return min(eligible) if eligible else None


def frozen():
    x,y,t,cal,test=setup(extra=True)
    win=confidence(x,y,19)
    joint=confidence(x,y,49)
    models=dict(original=confidence(x,y,0),winner=win,both=joint,blend=lambda d:.5*(win(d)+joint(d)))
    gates={k:gate(cal,f) for k,f in models.items()}
    pairs=np.sort(measurements([b[:2] for block,*_ in cal for b in block])[2])
    assert len(pairs)==411840
    floors={k:np.nextafter(pairs[-1-k],np.inf) for k in [1647,823,411,205]}
    assert t==floors[1647]
    assert all((pairs>=v).sum()<=k for k,v in floors.items())
    return models,gates,floors,test


def main():
    prior={(r['arm'],int(r['panel']),r['scope']):r for r in csv.DictReader(
        (BASE/'relative-winner.csv').open())}
    models,gates,floors,test=frozen()
    rows=[]
    for name,f in models.items():
        for i,(block,d,y,ids) in enumerate(test):
            h=gates[name]
            conf=f(d)
            prev=np.ones_like(y)
            pairs=np.stack([measurements([b[:2]])[2] for b in block])
            for limit,t in floors.items():
                accept=(d[:,:,0]>=t)&(d[:,:,1]>0)&(conf>=h)
                assert not (accept&~prev).any()
                prev=accept
                for scope,n in [('first',1),('all',42)]:
                    hit=(accept&y)[:n,:44]
                    err=accept[:n,44:]
                    v=dict(correct=hit.sum(),rank=y[:n].sum(),unknown=err.sum(),
                           wrong=accept[:n,:44].sum()-hit.sum(),false_pairs=(pairs[:n]>=t).sum(),
                           ever=len(set(ids[:n,44:][err])),plus=hit[:,::2].sum(),minus=hit[:,1::2].sum())
                    if limit==1647 and name!='blend':
                        assert all(int(prior[name,i,scope][k])==a for k,a in v.items())
                    rows.append(dict(arm=name,panel=i,scope=scope,limit=limit,t=t,h=h,
                                     known=44*n,absent=40*n,pairs=pairs[:n].size,**v))
    assert len(rows)==192
    print('selection',choose(rows))
    save(ROOT/'confidence-floor.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
