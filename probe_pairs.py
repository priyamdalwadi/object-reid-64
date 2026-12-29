"""Run in CameraLab after probe_gallery."""
from probe_gallery import samples,enrich,np,table,ROOT,save,threadpool_limits
from collections import Counter,defaultdict
import hashlib


def run():
    rows,summary=[],[]
    actual=table('azimuth-images')
    hashes={(r['spin'],int(r['degrees'])):r['sha256'] for r in actual}
    prior=table('probe-gallery')
    stats=defaultdict(list)
    exposure=defaultdict(Counter)
    for fold,source,target,cal,panels in samples([.5],enrich,records=True):
        def select(group):
            return [(a,x,y['cyclic']) for a,x,y in group]
        from probe_offset import regression
        maps,mu,_=regression(select(source),select(target),.1,True)
        gate,=[r for r in table('probe-gallery-audit') if r['arm']=='cyclic' and
               r['role']=='cal' and int(r['fold'])==fold]
        t,h=float(gate['t']),float(gate['h'])
        for (cat,start),((s,m,c,right,probe),x,y) in panels.items():
            names=[r['spin'] for r in actual if r['category']==cat and r['degrees']=='0']
            names=np.array_split(sorted(names,key=lambda j:
                hashlib.sha256(('domain-v1/'+j).encode()).digest()),2)[fold]
            n=len(s)
            assert n==len(names)
            idx=2*probe+np.arange(2*n)%2
            delta=(x-mu)@maps['both']
            raw=s-delta[idx,0,None]
            win=(np.arange(n)[:,None]+s.argmax(2))%n
            gap=s.max(2)-np.sort(s,2)[:,:,-2]
            conf=c-delta[idx,1]
            off=y['secondary'][idx,win]-delta[idx,1]
            assert np.allclose(off+gap*.5,conf)
            ok=(raw.max(2)>=t)&(conf>=h)
            hit=ok[:,:44]&right
            err=ok[:,44:]
            for scope,end in [('first',1),('all',n)]:
                r,=[r for r in prior if r['arm']=='cyclic' and int(r['fold'])==fold and
                    r['category']==cat and int(r['start'])==start and r['scope']==scope]
                assert (hit[:end].sum(),err[:end].sum(),(raw[:end][m[:end]]>=t).sum(),
                        (ok[:end,:44]&~right[:end]).sum())==tuple(int(r[k]) for k in
                            ['correct','unknown','false_pairs','wrong'])
            mate=y['raw'][idx,probe]-delta[idx,0]
            margin=raw.max(2)-mate
            thin=x[idx,0]<np.log(.5)
            for group in (0,1):
                a,b=thin[:,:44]==group,thin[:,44:]==group
                vals=margin[:,44:][b&err]
                rows.append(dict(fold=fold,category=cat,start=start,thin=group,known=a.sum(),
                    hits=(a&hit).sum(),needs_gap=(a&hit&(off[:,:44]<h)).sum(),
                    absent=b.sum(),errors=len(vals),false_gap=(b&err&(off[:,44:]<h)).sum(),
                    beats=(vals>0).sum(),ties=(vals==0).sum(),loses=(vals<0).sum()))
            ids=(np.arange(n)[:,None]+np.arange(n))%n
            available=ids[:,:,None]==np.arange(n)
            present=available[:,:22].any(1).astype(int)
            counts=2*((1-present).T@present)
            assert counts.sum()==22*err.size
            groups=[('all','all'),(fold,cat)]
            for i,j in zip(*np.nonzero(counts)):
                for key in groups:
                    exposure[key][names[i],names[j]]+=counts[i,j]
            for i,j in zip(*np.nonzero(err)):
                col=j+44
                a,b=names[probe[i,col]],names[win[i,col]]
                photo=hashes[a,(start+90+180*(col%2))%360]
                for key in groups:
                    stats[key].append(((a,b),photo,start))
    for key,counts in exposure.items():
        events=stats[key]
        freq=Counter(p for p,_,_ in events)
        assert all(counts[k]>=v for k,v in freq.items())
        starts=defaultdict(set)
        for pair,_,start in events:
            starts[pair].add(start)
        summary.append(dict(fold=key[0],category=key[1],errors=len(events),pairs=len(freq),
            sources=len({a for a,b in freq}),winners=len({b for a,b in freq}),
            photos=len({v for _,v,_ in events}),pair_photos=len({(p,v) for p,v,_ in events}),
            reciprocal_pairs=sum((b,a) in freq for a,b in freq)//2,
            multi=sum(len(v)>1 for v in starts.values()),top5=sum(v for _,v in freq.most_common(5)),
            opportunities=sum(counts.values()),affected_opportunities=sum(counts[k] for k in freq)))
    assert len(stats['all','all'])==1627
    save(ROOT/'probe-pairs.csv',rows)
    save(ROOT/'probe-pairs-summary.csv',summary)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
