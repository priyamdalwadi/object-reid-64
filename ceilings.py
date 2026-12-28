"""Hindsight only. Do not reuse these cutoffs for evaluation."""
from nuisance import (np,BASE,ROOT,save,csv,threadpool_limits,datasets,profiles,
                      transform,encode_panel,fit_scores,simulate)
from hue import shifts
from quarter_final import measurements


def scores():
    old={(r['mode'],int(r['panel']),int(r['shift'])):r
         for r in csv.DictReader((BASE/'nuisance-shifts.csv').open())}
    cache=np.load(ROOT/'signed.npz')
    bank=[(i,c,ref,d,profiles(z,cache['arr_'+str(i)])) for i,c,ref,d,z in datasets()]
    for mode,n,strength in [('project0x0',0,0),('project4x0.5',4,.5)]:
        panels=[]
        for i,c,ref,d,p in bank:
            a,_=transform(ref,d,n,strength)
            panels.append((i,c,encode_panel(ref,a,p)))
        parts=[]
        for i,c,s,t,h in fit_scores(panels):
            rr,_,_=simulate(s,i,c,t,h)
            for row in rr:
                prev=old[mode,i,row['shift']]
                assert all(row[k]==int(prev[k]) for k in list(row)[3:])
                assert (t,h)==(float(prev['t']),float(prev['h']))
            parts.append((i,c,s,t,h))
        yield mode,parts


def table(part,first):
    i,c,s,t,h=part
    mats=[(a,b) for g,u,a,b in shifts(s)]
    k,u,p=measurements(mats[:1] if first else mats)
    def values(v,ok):
        a,b=v[:2]
        return np.vstack([a,b,a+.5*b,a-t,a+.5*b-h])[:,ok]
    return values(k,k[3]),values(u,u[1]>0),np.vstack([p,p-t]),len(k[0]),len(u[0])


def maximum(k,u,p,bu,bp,raw):
    ps=np.sort(p)
    best=(0,0,0,np.inf,np.inf)
    for t in np.unique(k[0]):
        bad=len(ps)-np.searchsorted(ps,t)
        if bad>bp:
            continue
        b=u[1,u[0]>=t]
        h=-np.inf
        if len(b)>bu:
            if raw:
                continue
            h=np.nextafter(np.partition(b,-bu-1)[-bu-1],np.inf)
        hits=np.count_nonzero((k[0]>=t)&(k[1]>=h))
        best=max(best,(hits,-np.count_nonzero(b>=h),-int(bad),t,h))
    hits,neg_u,neg_p,t,h=best
    assert hits==np.count_nonzero((k[0]>=t)&(k[1]>=h))
    assert -neg_u==np.count_nonzero((u[0]>=t)&(u[1]>=h))<=bu
    assert -neg_p==np.count_nonzero(p>=t)<=bp
    return hits,-neg_u,-neg_p,t,h


def run():
    out=[]
    for mode,parts in scores():
        for scope in ['first','all']:
            data=[(r[1],table(r,scope=='first')) for r in parts]
            for cat in sorted(set(c for c,d in data))+['pooled']:
                cols=list(zip(*(d for c,d in data if cat=='pooled' or c==cat)))
                k,u,p=map(np.hstack,cols[:3])
                known,absent=map(sum,cols[3:])
                bu,bp=(absent-1)//100,(p.shape[1]-1)//100
                for rule,ix in [('raw',[0,1]),('gap',[0,1]),('sum',[0,2]),('offset',[3,4])]:
                    hits,bad,pair,t,h=maximum(k[ix],u[ix],p[int(rule=='offset')],bu,bp,rule=='raw')
                    row=dict(mode=mode,scope=scope,category=cat,rule=rule,known=known,
                             required=(85*known+99)//100,rank=k.shape[1],correct=hits,
                             absent=absent,unknown=bad,limit_unknown=bu,pairs=p.shape[1],
                             false_pairs=pair,limit_pairs=bp,t=t,h=h)
                    out.append(row)
                    if cat=='pooled':
                        print(mode,scope,rule,hits,bad,pair,flush=True)
                        if rule=='offset':
                            a=np.count_nonzero((k[3]>=0)&(k[4]>=0))
                            b=np.count_nonzero((u[3]>=0)&(u[4]>=0))
                            e=np.count_nonzero(p[1]>=0)
                            old=next(r for r in csv.DictReader((BASE/'nuisance-summary.csv').open())
                                     if r['mode']==mode and r['scope']==scope and r['category']=='pooled')
                            assert (a,b,e)==tuple(int(old[key]) for key in ['correct','unknown','false_pairs'])
    save(ROOT/'ceilings.csv',out)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
