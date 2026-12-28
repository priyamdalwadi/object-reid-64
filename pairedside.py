"""Matched absent probes. No evidence pooling in the matcher."""
from hue import gates,truth,shifts,logistic,score,lru_cache
from bitloss import inputs,np,BASE,ROOT,save,csv,threadpool_limits
from opposite import result


def folds(bank):
    train={}
    for i,c,x in bank:
        u=np.arange(22,x.shape[1])
        ix=np.r_[np.arange(44),2*u+u%2]
        train.setdefault(c,[]).append((x[ix,:22],x[44:,:22]))

    @lru_cache(None)
    def fit(cats):
        samples=[]
        for c in cats:
            for x,_ in train[c]:
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                samples.append((x.reshape(-1,x.shape[2]),y.ravel(),w.ravel()/len(train[c])))
        return logistic(tuple(map(np.concatenate,zip(*samples))),True)

    for c in train:
        tr=tuple(sorted(set(train)-{c}))
        inner={k:[] for k in ['original','balanced','expanded']}
        for b in tr:
            head=fit(tuple(k for k in tr if k!=b))
            for x,y in train[b]:
                s=score(x,head)
                v=score(y,head)
                inner['original'].append((s[:44],s[44:]))
                inner['balanced'].extend([(s[:44],v[::2]),(s[:44],v[1::2])])
                inner['expanded'].append((s[:44],v))
        cuts={k:gates(v,.5) for k,v in inner.items()}
        assert cuts['balanced'][1]==cuts['expanded'][1]
        for i,k,x in bank:
            if k==c:
                yield i,c,score(x,fit(tr)),cuts


def run():
    old={(int(r['panel']),int(r['shift'])):r for r in csv.DictReader((BASE/'studio-shifts.csv').open())
         if r['mode']=='shape_clean'}
    bank=[(i,c,x) for i,c,aux,f,x in inputs()]
    rows=[]
    summary=[]
    for i,c,s,cuts in folds(bank):
        for mode,(t,h) in cuts.items():
            seen=[set(),set()]
            panel=[]
            for j,(g,u,a,b) in enumerate(shifts(s)):
                both=s[(2*u[:,None]+[0,1]).ravel()][:,g]
                ix=2*np.arange(len(u))+u%2
                assert np.array_equal(both[ix],b)
                r=result([(a,both)],.5,t,h)
                left,right=np.sort(both,axis=1)[:,-2:].T
                ok=(right>left)&(right>=t)&(right+.5*(right-left)>=h)
                v=ok.reshape(-1,2)
                wrong=(both>=t).sum(1)
                base=r['false_pairs']-wrong.sum()
                assert ok.sum()==r['unknown']
                if mode=='original':
                    prev=old[i,j]
                    replay=result([(a,b)],.5,t,h)
                    assert all(replay[key]==int(prev[key]) for key in replay)
                    assert int(ok[ix].sum())==replay['unknown']
                    assert base+wrong[ix].sum()==replay['false_pairs']
                for side in [0,1]:
                    seen[side].update(u[v[:,side]])
                panel.append(dict(mode=mode,panel=i,category=c,shift=j,t=t,h=h,**r,
                                  events=len(u),positive=v[:,0].sum(),negative=v[:,1].sum(),
                                  original=ok[ix].sum(),opposite=ok[ix^1].sum(),
                                  either=v.any(1).sum(),both_sides=v.all(1).sum(),
                                  known_fp=base,positive_fp=wrong[::2].sum(),negative_fp=wrong[1::2].sum(),
                                  original_fp=wrong[ix].sum(),opposite_fp=wrong[ix^1].sum()))
            rows.extend(panel)
            for scope,part in [('first',panel[:1]),('all',panel)]:
                totals={k:sum(r[k] for r in part) for k in list(panel[0])[6:]}
                assert totals['unknown']==totals['either']+totals['both_sides']
                n=len(panel)-22 if scope=='first' else len(panel)
                unique=totals['either'] if scope=='first' else len(seen[0]|seen[1])
                repeat=totals['both_sides'] if scope=='first' else len(seen[0]&seen[1])
                summary.append(dict(mode=mode,scope=scope,panel=i,category=c,**totals,
                                    identities=n,ever=unique,ever_both=repeat))
    for mode in ['original','balanced','expanded']:
        for scope in ['first','all']:
            part=[r for r in summary if r['mode']==mode and r['scope']==scope]
            totals={k:sum(r[k] for r in part) for k in list(part[0])[4:]}
            summary.append(dict(mode=mode,scope=scope,panel='all',category='all',**totals))
            print(mode,scope,totals,flush=True)
    save(ROOT/'pairedside-summary.csv',summary)
    save(ROOT/'pairedside-shifts.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
