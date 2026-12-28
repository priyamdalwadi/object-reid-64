"""Single-query confidence from nonwinning candidates only."""
from invariant import main,np,csv,BASE,ROOT,save,threadpool_limits
from physical_transfer import MASK
from quarter_final import measurements
from center import floor_for


def context(scores):
    z=np.sort(scores,axis=1)
    top=z[:,-1]
    gap=top-z[:,-2]
    rest=z[:,:-1]
    count=(rest>MASK).sum(1)
    eligible=(gap>0)&(count>0)
    rest=np.where(rest>MASK,rest,0.)
    mean=rest.sum(1)/count.clip(1)
    sd=np.sqrt((np.square(rest).sum(1)/count.clip(1)-mean**2).clip(0))
    j=np.arange(len(top))
    n=rest.shape[1]-1
    median=.5*(rest[j,n-count//2]+rest[j,n-(count-1).clip(0)//2])
    raw=top+.5*gap
    outputs=dict(original=raw,halfmean=raw-.5*mean,mean=raw-mean,
                 halfmedian=raw-.5*median,median=raw-median,
                 standard=(raw-mean)/sd.clip(1))
    return {k:np.where(eligible,v,MASK) for k,v in outputs.items()}


def evaluate():
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'invariant-axes.csv').open())}
    rows=[]

    def observe(mode,i,cal,block,t,h):
        _,_,pairs=measurements([cal[:2]])
        assert len(pairs)==6116 and len(cal[1])==236
        loose=floor_for(pairs,9*len(pairs)//10)
        assert (pairs>=loose).sum()<=55 and MASK<loose<=t
        cut={k:floor_for(v,len(v)) for k,v in context(cal[1]).items()}
        assert cut['original']==h
        for scope,n in [('first',1),('all',140)]:
            mats=[e[:2] for e in block[:n]]
            k,u,p=measurements(mats)
            kc,uc=[context(np.vstack(v)) for v in zip(*mats)]
            ref=k[3]&(k[0]>=t)&(kc['original']>=h)
            old=(u[0]>=t)&(uc['original']>=h)
            for label,a in [('strict',t),('loose',loose)]:
                for rule,b in cut.items():
                    assert b>MASK
                    eligible=k[3]&(k[0]>=a)
                    known=(k[0]>=a)&(kc[rule]>=b)
                    hit=known&k[3]
                    unknown=(u[0]>=a)&(uc[rule]>=b)
                    d=dict(correct=hit.sum(),known=len(hit),plus=hit[::2].sum(),minus=hit[1::2].sum(),
                           wrong=(known&~k[3]).sum(),unknown=unknown.sum(),absent=len(unknown),
                           positive=unknown[::2].sum(),negative=unknown[1::2].sum(),
                           either=unknown.reshape(-1,2).any(1).sum(),false_pairs=(p>=a).sum(),pairs=len(p))
                    if label=='strict' and rule=='original':
                        assert all(v==int(prior[mode,scope,str(i)][key]) for key,v in d.items())
                    d.update(ceiling=eligible.sum(),gained=(hit&~ref).sum(),lost=(ref&~hit).sum(),
                             new_false=(unknown&~old).sum(),removed_false=(old&~unknown).sum())
                    rows.append(dict(mode=mode,floor=label,rule=rule,scope=scope,panel=i,t=a,h=b,**d))

    main(True,observe)
    keys=list(rows[0])[:4]
    for fields in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        group=[r for r in rows if tuple(r[k] for k in keys)==fields]
        assert len(group)==3
        d={k:sum(r[k] for r in group) for k in list(rows[0])[7:]}
        rows.append(dict(zip(keys,fields),panel='pooled',t='',h='',**d))
        if fields[-1]=='all':
            print(*fields[:3],d['correct'],d['unknown'],d['false_pairs'],d['ceiling'])
    save(ROOT/'turn-context.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        evaluate()
