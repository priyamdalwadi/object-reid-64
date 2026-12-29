"""Six development arms using relative silhouette coordinates."""
from group_cal import (np,BASE,ROOT,csv,run,combine,calibrate,audit,outcomes,save,
                       threadpool_limits,fit_arm,mix)
from relative_inputs import development


def heads_for(fit):
    heads=[]
    for rule,a in [('native',1),(np.max,2)]:
        head,kwargs=fit_arm([combine(d,rule) for d in fit],None,None,('asinh',a),{})
        heads.append((head,rule,kwargs))
    return heads


def select(rows):
    def key(q):
        r=[d for d in rows if d['style']=='canonical' and d['scope']=='all' and int(d['q'])==q]
        assert len(r)==3
        def total(k):
            return sum(int(d[k]) for d in r)
        rates=[total('unknown')/total('absent'),total('false_pairs')/total('pairs')]
        return max(rates)>=.01,sum(max(x-.01,0) for x in rates),-total('correct'),q
    return min((0,10,25),key=key)


def main():
    prior={(d['panel'],d['scope']):d for d in csv.DictReader((BASE/'position-check.csv').open())
           if d['mode']=='cls' and d['arm']=='constant'}
    rows=[]
    baseline={}
    def inspect(i,packs):
        assert all(pack[-1].nbytes==140*64 for pack,_ in packs)
    def observe(i,fit,bank,large,widths):
        block,t,h=calibrate(mix(heads_for(fit),bank))
        hit,err,_=outcomes(block,t,h)
        if not q:
            baseline[i]=hit,err
        ref,base=baseline[i]
        for scope,n in [('first',1),('all',140)]:
            d=audit(block[:n],'sum',t,h)
            if not q and style=='native':
                row=prior[str(i),scope]
                assert (t,h)==(float(row['t']),float(row['h']))
                assert all(int(row[k])==v for k,v in d.items())
            d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                     added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
            rows.append(dict(style=style,q=q,panel=i,scope=scope,t=t,h=h,**d))
        print(style,q,i,d['correct'],d['unknown'],flush=True)
    ids,bounds,p,pixels=development(True)
    for style in ['native','canonical']:
        for j,q in enumerate([0,10,25]):
            fields=(p,pixels) if style=='canonical' else (None,None)
            run(observe,inspect=inspect,relative=(ids,bounds[:,j],*fields))
    assert len(rows)==36
    save(ROOT/'relative-shape.csv',rows)
    print('selected',select(rows))


if __name__=='__main__':
    with threadpool_limits(1):
        main()
