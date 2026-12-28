from roles import np, csv, BASE, ROOT, save, inputs, folds, threadpool_limits, gates, result
from quarter_final import measurements


def budgets(d):
    return (len(d[2])-1)//100,(len(d[1][0])-1)//100


def confidence(row,mode):
    a,b,_,_=row
    return {'raw':np.zeros_like(a),'sum':a+.5*b,'gap':b}[mode]


def options(d,mode,budget):
    k,u,p=d
    bp,bu=budget
    yield 0,0,0,np.inf,0.
    x,y=confidence(k,mode),confidence(u,mode)
    ps=np.sort(p)
    for t in np.unique(k[0][k[3]]):
        fp=len(p)-int(np.searchsorted(ps,t))
        if fp>bp:
            continue
        a=np.sort(x[k[3]&(k[0]>=t)])
        b=np.sort(y[(u[0]>=t)&(u[1]>0)])
        if mode=='raw':
            if len(b)<=bu:
                yield len(a),len(b),fp,t,0.
            continue
        for i in range(min(len(b),bu)+1):
            g=np.nextafter(b[-1-i],np.inf) if i<len(b) else -np.inf
            fa=len(b)-int(np.searchsorted(b,g))
            hits=len(a)-int(np.searchsorted(a,g))
            yield hits,fa,fp,t,g


def optimum(d,mode):
    return max(options(d,mode,budgets(d)),key=lambda r:(r[0],-r[1],-r[2],r[3],r[4]))


def frontier(parts,mode,budget):
    dp={(0,0):0}
    bp,bu=budget
    for d in parts:
        choices={}
        for h,u,p,_,_ in options(d,mode,budget):
            choices[p,u]=max(choices.get((p,u),0),h)
        nxt={}
        for (p,u),h in dp.items():
            for (a,b),v in choices.items():
                if p+a<=bp and u+b<=bu:
                    key=p+a,u+b
                    nxt[key]=max(nxt.get(key,0),h+v)
        dp=nxt
    return max((h,-u,-p) for (p,u),h in dp.items())


def counts(d,mode,t,g):
    k,u,p=d
    def accepted(r):
        return (r[0]>=t)&(r[1]>0)&(confidence(r,mode)>=g)
    return int(sum(accepted(k)&k[3])), int(sum(accepted(u))), int(sum(p>=t))


def run():
    panels=list(folds(inputs('role')))
    prior={r['category']:r for r in csv.DictReader((BASE/'roles.csv').open())
           if r['mode']=='role' and r['h']=='0.5'}
    pooled=measurements(sum([ev for _,_,ev in panels],[]))
    assert budgets(pooled)==(274,8)
    rows=[]
    for mode in ['raw','sum','gap']:
        parts=[]
        totals=[]
        for c,inner,ev in panels:
            r=result(ev,.5,*gates(inner,.5))
            assert all(int(prior[c][k])==r[k] for k in r)
            training=measurements(inner)
            d=measurements(ev)
            parts.append(d)
            h,u,p,t,g=optimum(training,mode)
            assert counts(training,mode,t,g)==(h,u,p)
            h,u,p=counts(d,mode,t,g)
            totals.append((h,u,p))
            rows.append([mode,'nested',c,t,g,h,u,p])
        total=np.sum(totals,axis=0)
        rows.append([mode,'nested','all','','',*total])
        h,u,p,t,g=optimum(pooled,mode)
        assert counts(pooled,mode,t,g)==(h,u,p)
        rows.append([mode,'shared hindsight','all',t,g,h,u,p])
        a,b,e=frontier(parts,mode,budgets(pooled))
        assert a>=h
        rows.append([mode,'category hindsight','all','','',a,-b,-e])
        print(mode,total,h,a)
    with (ROOT/'limits.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('mode stage category raw_floor extra_floor hits unknown false_pairs'.split())
        w.writerows(rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
