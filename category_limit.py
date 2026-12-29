"""Label-aware diagnostics only. From CameraLab after dual_gate."""
from dual_gate import run,table,save,ROOT,np,threadpool_limits
from template_veto import check,options,solve
from collections import defaultdict


def main():
    check()
    raw=[r for r in table('dual-gate') if r['arm']=='scaled_score']
    events={}
    def collect(fold,cat,angle,block,high,t,h):
        s,m,c,right,probe=block
        n=len(s)
        winner=(s.argmax(2)+np.arange(n)[:,None])%n
        assert np.array_equal(right,(winner[:,:44]==probe[:,:44])&np.isfinite(c[:,:44]))
        good=np.pad(right,((0,0),(0,2*n-44)))
        absent=np.broadcast_to(np.arange(2*n)>=44,c.shape)
        passed=s.max(2)>=t
        accept=passed&(c>=h)
        for scope,k in [('first',1),('all',n)]:
            r,=[r for r in raw if int(r['fold'])==fold and r['category']==cat and
                int(r['start'])==angle and r['scope']==scope]
            counts=dict(known=right[:k].size,absent=absent[:k].sum(),rank=right[:k].sum(),
                        correct=(good[:k]&accept[:k]).sum(),unknown=(absent[:k]&accept[:k]).sum(),
                        pairs=m[:k].sum(),false_pairs=(s[:k][m[:k]]>=t).sum(),
                        eligible=(good[:k]&passed[:k]).sum())
            assert all(str(v)==r[key] for key,v in counts.items())
            assert float(r['h'])==h and float(r['t'])==t
        for flag in [0,1]:
            ix=high[winner]==flag
            events[fold,cat,flag,angle]=tuple(a[ix] for a in [c,good,absent,passed,accept])
    run(collect)
    assert len(events)==64
    rows,coverage=[],[]
    for scope in [0,1,'pooled']:
        selected={k:v for k,v in events.items() if scope in [k[0],'pooled']}
        refs=[r for r in raw if scope in [int(r['fold']),'pooled'] and r['scope']=='all']
        def total(key):
            return sum(int(r[key]) for r in refs)
        known,absent=total('known'),total('absent')
        assert total('false_pairs')*100<total('pairs')
        target=(85*known+99)//100
        budget=(absent-1)//100
        previous={}
        for depth,label in enumerate(['fold','category','disagreement','start'],1):
            groups=defaultdict(list)
            for k,v in selected.items():
                groups[k[:depth]].append(v)
            cells=[]
            for key,values in groups.items():
                c,y,u,p,a=map(np.concatenate,zip(*values))
                cells.append((c,y,u,p))
                if scope=='pooled':
                    coverage.append(dict(level=label,fold=key[0],category=key[1] if depth>=2 else 'all',
                        high=key[2] if depth>=3 else 'all',start=key[3] if depth==4 else 'all',
                        known=(~u).sum(),absent=u.sum(),rank=y.sum(),eligible=(y&p).sum(),
                        correct=(y&a).sum(),unknown=(u&a).sum(),charged=(u&p&np.isfinite(c)).sum()))
            assert sum(u.sum() for _,_,u,_ in cells)==absent
            assert sum((~u).sum() for _,_,u,_ in cells)==known
            opt={}
            for mode in ['fixed','ungated','privileged']:
                blocks=[]
                for c,y,u,p in cells:
                    use=(y|u)&np.isfinite(c)
                    if mode=='fixed':
                        use&=p
                    elif mode=='privileged':
                        use&=p|y
                    blocks.append(options(c[use],y[use]))
                cost,hits=solve(blocks,target,budget)
                assert hits>=previous.get(mode,0)
                previous[mode]=hits
                opt[mode]=hits
                assert (hits>=target)==(0<=cost<=budget)
                if mode=='fixed' and depth==1 and scope!='pooled':
                    r,=[r for r in table('dual-gate-budget') if r['arm']=='scaled_score' and int(r['fold'])==scope]
                    assert hits==int(r['correct'])
                rows.append(dict(scope=scope,level=label,mode=mode,groups=len(cells),known=known,
                    absent=absent,target=target,budget=budget,max_hits=hits,min_errors=cost))
            assert opt['privileged']>=max(opt.values())
            print(scope,label,opt,flush=True)
    save(ROOT/'category-limit.csv',rows)
    save(ROOT/'category-limit-support.csv',coverage)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
