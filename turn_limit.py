"""Cross-panel gates and separate retrospective ceilings."""
from stripes import (np,ROOT,BASE,csv,save,gallery,MASK,threadpool_limits,run)
from quarter_final import measurements
from ceilings import maximum


def trials(s,count):
    return [gallery(s,j) for j in range(count)]


def optimum(block,rule):
    k,u,p=measurements([(a,b) for a,b,size,ids in block])
    assert (len(k[0]),len(u[0]),len(p))==(44*len(block),236*len(block),6116*len(block))
    def vals(v,ok):
        a,b=v[:2]
        return np.stack([a[ok],(b if rule=='gap' else a+.5*b)[ok]])
    return maximum(vals(k,k[3]),vals(u,u[1]>0),p,(len(u[0])-1)//100,(len(p)-1)//100,False)


def audit(block,rule,t,h,beta=.5):
    k,u,p=measurements([(a,b) for a,b,size,ids in block])
    assert t>MASK
    def pass_gate(v):
        a,b=v[:2]
        return (a>=t)&(b>0)&((b if rule=='gap' else a+beta*b)>=h)
    raw=k[0]>=t
    right=k[3]
    accepted=pass_gate(k)
    ok=right&accepted
    missing=np.concatenate([a[np.arange(44),np.arange(44)//2]==MASK for a,_,_,_ in block])
    assert not np.any(missing&right)
    unknown=pass_gate(u).reshape(-1,2)
    ids=np.concatenate([e for _,_,_,e in block])
    hits=unknown.any(1)
    d=dict(correct=ok.sum(),known=len(ok),rank=right.sum(),plus=ok[::2].sum(),minus=ok[1::2].sum(),
           invalid=missing.sum(),misrank=(~right&~missing).sum(),raw_reject=(right&~raw).sum(),
           confidence_reject=(right&raw&~accepted).sum(),wrong=(accepted&~right).sum(),
           unknown=unknown.sum(),absent=unknown.size,positive=unknown[:,0].sum(),negative=unknown[:,1].sum(),
           either=hits.sum(),ever=len(np.unique(ids[hits])),ids=len(np.unique(ids)),
           false_pairs=(p>=t).sum(),pairs=len(p))
    assert sum(d[key] for key in ['invalid','misrank','raw_reject','confidence_reject','correct'])==d['known']
    return d


def main():
    prior={(r['mode'],r['scope'],int(r['panel'])):r for r in csv.DictReader((BASE/'stripes-summary.csv').open())
           if r['panel']!='pooled'}
    bank={}
    def stash(mode,i,cal,s,t,h):
        if mode in ['global','short','lab_max']:
            bank.setdefault(mode,[]).append((i,cal,s,t,h))
    run(stash)
    out=[]
    hindsight=[]
    for mode,entries in bank.items():
        blocks=[]
        summary={}
        for i,cal,s,t,h in entries:
            inner=trials(cal,140)
            test=trials(s,140)
            blocks.append(test)
            for rule in ['baseline','gap','sum']:
                if rule=='baseline':
                    a,b=t,h
                else:
                    _,_,_,a,b=optimum(inner,rule)
                for scope,part in [('first',test[:1]),('all',test)]:
                    d=audit(part,rule,a,b)
                    if rule=='baseline':
                        r=prior[mode,scope,i]
                        assert all(d[k]==int(r[k]) for k in d if k in r)
                    out.append(dict(mode=mode,gate=rule,scope=scope,panel=i,t=a,h=b,**d))
                    summary.setdefault((rule,scope),[]).append(d)
        for (rule,scope),rows in summary.items():
            d={k:sum(r[k] for r in rows) for k in rows[0]}
            out.append(dict(mode=mode,gate=rule,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,rule,scope,d['correct'],d['unknown'],d['false_pairs'])
        for scope,n in [('first',1),('all',140)]:
            pooled=sum([v[:n] for v in blocks],[])
            for rule in ['gap','sum']:
                hits,unknown,pair,t,h=optimum(pooled,rule)
                counts=[audit(v[:n],rule,t,h) for v in blocks]
                assert [sum(d[k] for d in counts) for k in ['correct','unknown','false_pairs']]==[hits,unknown,pair]
                hindsight.append(dict(mode=mode,gate=rule,scope=scope,correct=hits,unknown=unknown,false_pairs=pair,t=t,h=h))
                print('hindsight',mode,rule,scope,hits)
    save(ROOT/'turn-limit-results.csv',out)
    save(ROOT/'turn-limit-hindsight.csv',hindsight)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
