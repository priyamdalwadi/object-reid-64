"""Prospective calibration sensitivity and separate retrospective diagnostics."""
from two_way import np,csv,ROOT,BASE,save,threadpool_limits,run
from turn_limit import measurements,maximum,audit
from center import floor_for


def main():
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'two-way.csv').open())
           if r['mode']=='setup1' and float(r['weight'])==.25}
    rows=[]
    blocks=[]
    hindsight=[]
    betas=[.5,1.,2.]
    budgets=[12,24,36]

    def observe(i,cal,block):
        blocks.append(block)
        _,u,p=measurements([cal[:2]])
        assert len(u[0])==236 and len(p)==6116
        for limit in budgets:
            t=np.nextafter(np.sort(p)[-1-limit],np.inf)
            assert (p>=t).sum()<=limit
            for beta in betas:
                confidence=u[0]+beta*u[1]
                h=floor_for(confidence,len(confidence))
                assert (confidence>=h).sum()<=2
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h,beta)
                    control=prior[scope,str(i)]
                    if limit==12 and beta==.5:
                        assert all(d[k]==int(control[k]) for k in d)
                    assert d['rank']==int(control['rank'])
                    rows.append(dict(limit=limit,beta=beta,scope=scope,panel=i,t=t,h=h,**d))
    run(observe)
    for scope,n in [('first',1),('all',140)]:
        k,u,p=measurements([a[:2] for block in blocks for a in block[:n]])
        assert len(k[0])==132*n and len(u[0])==708*n and len(p)==18348*n
        for limit in budgets:
            pairs=set()
            for beta in betas:
                group=[r for r in rows if (r['limit'],r['beta'],r['scope'])==(limit,beta,scope)]
                assert len(group)==3
                d={key:sum(r[key] for r in group) for key in list(rows[0])[6:]}
                pairs.add(d['false_pairs'])
                rows.append(dict(limit=limit,beta=beta,scope=scope,panel='pooled',t='',h='',**d))
                print(scope,limit,beta,d['correct'],d['unknown'],d['false_pairs'])
            assert len(pairs)==1
        for beta in betas:
            def vals(v,ok):
                return np.stack([v[0][ok],(v[0]+beta*v[1])[ok]])
            hits,unk,pair,t,h=maximum(vals(k,k[3]),vals(u,u[1]>0),p,
                                       (len(u[0])-1)//100,(len(p)-1)//100,False)
            check=[audit(b[:n],'sum',t,h,beta) for b in blocks]
            assert [sum(d[key] for d in check) for key in ['correct','unknown','false_pairs']]==[hits,unk,pair]
            hindsight.append(dict(scope=scope,beta=beta,t=t,h=h,correct=hits,known=len(k[0]),
                                  unknown=unk,absent=len(u[0]),false_pairs=pair,pairs=len(p)))
            print('hindsight',scope,beta,hits,unk,pair)
    save(ROOT/'two-way-gates.csv',rows)
    save(ROOT/'two-way-hindsight.csv',hindsight)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
