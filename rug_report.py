"""Shared rules for rug searches."""
from gate_sweep import collect,sweep,np,ROOT,save,threadpool_limits


def gate(blocks):
    p,e,k,u=collect(blocks)
    (hit,neg,raw,t,h),_=sweep(p,e,len(p)*3//1000,0,(85*k+99)//100)
    assert -neg==0 and (p>=t).sum()==-raw
    return t,h


def report(name,role,blocks,gates):
    t,h=gates
    rows=[]
    for scope in ['first','all']:
        offenders=set()
        for start,(s,m,c,right,probe) in enumerate(blocks):
            n=1 if scope=='first' else len(s)
            accept=(s.max(2)>=t)&(c>=h)&np.isfinite(c)
            hit=accept[:n,:44]&right[:n]
            err=accept[:n,44:]
            offenders.update(probe[:n,44:][err])
            rows.append(dict(method=name,role=role,scope=scope,start=45*start,
                correct=hit.sum(),known=hit.size,rank=right[:n].sum(),unknown=err.sum(),
                absent=err.size,wrong=(accept[:n,:44]&~right[:n]).sum(),
                false_pairs=((s[:n]>=t)&m[:n]).sum(),pairs=m[:n].sum(),plus=hit[:,::2].sum(),
                minus=hit[:,1::2].sum(),t=t,h=h))
        for row in rows[-4:]:
            row['scope_offenders']=len(offenders)
        print(name,role,scope,[sum(r[k] for r in rows[-4:]) for k in
            ['correct','known','rank','unknown','absent','wrong','false_pairs','pairs']],flush=True)
    return rows
