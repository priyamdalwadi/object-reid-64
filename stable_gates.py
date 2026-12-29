"""From CameraLab after cue_rivals."""
from cue_rivals import run,np,gs,save,ROOT,table,threadpool_limits


def cutoff(x,budget):
    assert np.isfinite(x).all()
    if len(x)<=budget:
        return -np.inf
    v=np.partition(x,-1-budget)[-1-budget]
    assert (x>v).sum()<=budget<(x>=v).sum()
    return np.nextafter(v,np.inf)


def observe(fold,mode,blocks,tests,data,panels):
    control=mode+'_2000'
    gs.observe(fold,control,blocks,tests,4,2000)
    base,oracle=gs.audit[-2:]
    p,e,k,u=gs.collect(blocks)
    assert (len(p),k,u)==(1647360,42240,34560)
    assert all(np.isfinite(v[2]).all() for v in blocks+list(tests.values()))
    a,b,y=np.array(e).T
    assert (y==0).sum()==u
    gates=[base]
    for d in [2000,4000,8000]:
        cap=len(p)//d
        t=cutoff(p,cap)
        for kind in ['ind','seq']:
            eligible=(y==0)&((a>=t) if kind=='seq' else True)
            h=cutoff(b[eligible],17)
            if kind=='seq':
                assert gates[-1]['t']==t and gates[-1]['h']>=h
            ok=(a>=t)&(b>=h)
            gate=dict(base,arm=f'{mode}_{kind}{d}',t=t,h=h,cap=cap,
                      correct=(ok&(y==1)).sum(),unknown=(ok&(y==0)).sum(),
                      false_pairs=(p>=t).sum(),least_unknown='')
            assert gate['unknown']<=17 and gate['false_pairs']<=cap
            gates.append(gate)
            gs.audit.extend([gate,dict(oracle,arm=gate['arm'])])
    before={}
    for g in gates:
        t,h,arm=g['t'],g['h'],g['arm']
        failed=set()
        for j,(s,_,c,_,probe) in enumerate(blocks):
            bad=((s.max(2)>=t)&(c>=h))[:,44:]
            failed.update((j%6,int(i)) for i in probe[:,44:][bad])
        seen=set()
        for key,(s,m,c,right,probe) in tests.items():
            assert len(panels[key][2]['blob'])==64*len(s)
            raw=s.max(2)>=t
            ok=raw&(c>=h)
            hit=ok[:,:44]&right
            err=ok[:,44:]
            seen.update((key[0],int(i)) for i in probe[:,44:][err])
            if g is base:
                before[key]=hit,err
            old,prior=before[key]
            meta=dict(fold=fold,arm=arm,category=key[0],start=key[1])
            logs.append(dict(**meta,eligible=(raw[:,:44]&right).sum(),correct=hit.sum(),
                unknown=err.sum(),added=(err&~prior).sum(),prevented=(~err&prior).sum(),
                gained=(hit&~old).sum(),lost=(~hit&old).sum()))
            if g is not base:
                for scope,n in [('first',1),('all',len(s))]:
                    gs.rows.append(dict(**meta,scope=scope,correct=hit[:n].sum(),known=hit[:n].size,
                        unknown=err[:n].sum(),absent=err[:n].size,wrong=(ok[:n,:44]&~right[:n]).sum(),
                        false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum()))
        g.update(cal_products=len(failed),test_products=len(seen))
    for row in gs.audit:
        if row['role']=='hindsight':
            row.update(cal_products='',test_products='')


if __name__=='__main__':
    logs=[]
    with threadpool_limits(1):
        run(observe)
    for mode in ['top1','margin','rank']:
        arm=mode+'_2000'
        for path,rows in [('cue-rivals',gs.rows),('cue-rivals-audit',gs.audit)]:
            a=[row for row in table(path) if row['arm']==arm]
            b=[row for row in rows if row['arm']==arm]
            assert len(a)==len(b)>0 and all(str(v)==x[k] for x,z in zip(a,b) for k,v in z.items())
    assert len(gs.rows)==1344 and len(gs.audit)==84
    save(ROOT/'stable-gates.csv',gs.rows)
    save(ROOT/'stable-gates-paired.csv',logs)
    save(ROOT/'stable-gates-audit.csv',gs.audit)
