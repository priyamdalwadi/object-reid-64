"""Development only. Run in CameraLab after cross_gate."""
from cross_gate import split,deletion,samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from gate_rectangles import curve,allocate
from collections import defaultdict


def blocks(data,offset):
    for (cat,start),((s,m,c,right,probe),x,y) in data.items():
        idx=2*probe+np.arange(len(x))%2
        shift=offset(x)
        raw=s-shift[idx,0,None]
        assert np.array_equal(raw.argmax(2),s.argmax(2))
        top=raw.max(2)
        confidence=c-shift[idx,1]
        good=np.zeros_like(c,bool)
        good[:,:44]=right
        absent=np.broadcast_to(np.arange(len(x))>=44,c.shape)
        thin=x[idx,0]<np.log(.5)
        for h in [0,1]:
            for scope in ['all','first']:
                pick=thin==h
                if scope=='first':
                    pick[1:]=False
                if pick.any():
                    yield (cat,h,start,scope),(raw[m&pick[:,:,None]],top[pick],confidence[pick],
                                               good[pick],absent[pick],probe[pick])


def grouped(data,depth):
    groups=defaultdict(list)
    for k,v in data.items():
        if k[-1]=='all':
            groups[k[:depth]].append(v)
    return {k:tuple(map(np.concatenate,zip(*groups[k]))) for k in sorted(groups)}


def train(cells,factor):
    budget=(sum(v[4].sum() for v in cells.values())-1)//factor
    fronts=[]
    states=[]
    events=[]
    for p,r,c,y,u,_ in cells.values():
        cap=(len(p)-1)//100
        floor=np.nextafter(np.partition(p,-cap-1)[-cap-1],np.inf)
        use=(y|u)&np.isfinite(c)
        fronts.append(curve(r[use],c[use],y[use],budget,floor,True))
        states.append(allocate(fronts))
        events.append((p,list(zip(r[use],c[use],y[use].astype(int))),cap))
    best=states[-1][budget]
    remain=budget
    gates={}
    for j,k in reversed(list(enumerate(cells))):
        prev=states[j-1] if j else np.zeros(budget+1,int)
        options=prev[remain::-1]+fronts[j][:remain+1]
        amount=int(options.argmax())
        assert options[amount]==states[j][remain]
        p,e,cap=events[j]
        (hits,_,_,t,h),_=gs.sweep(p,e,cap,amount,10**9)
        assert hits==fronts[j][amount]
        gates[k]=np.array([t,h])
        remain-=amount
    return gates,budget,best


def apply(v,gate):
    p,r,c,y,u,ids=v
    t,h=gate
    errors=(p>=t).sum()
    ok=(r>=t)&(c>=h)
    hit=ok&y
    err=ok&u
    return hit,err,dict(correct=hit.sum(),known=(~u).sum(),unknown=err.sum(),absent=u.sum(),
                         wrong=(ok&~u&~y).sum(),false_pairs=errors,pairs=len(p))


def run():
    prior=[r for r in table('probe-gallery') if r['arm']=='cyclic']
    rows,logs,fit,identities=[],[],[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    keys=[]
    def collect(fold,views,*args):
        keys[:]=views.keys()
    for fold,source,target,cal,panels in samples([.5],enrich,target_hook=collect):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        labels=[f'{cat}/{i//2}' for (cat,_),(_,x,_) in zip(keys,target) for i in range(len(x))]
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        out,full=deletion(source,target,ids,center)
        def shift(x):
            return (x-mu)@maps['both']
        positions={}
        i=len(original)
        for _,x,_ in target:
            assert np.allclose(shift(x),full[i:i+len(x)],atol=1e-8,rtol=0)
            positions[id(x)]=out[i:i+len(x)]
            i+=len(x)
        assert i==len(out)
        data=dict(blocks(dict(zip(keys,target)),lambda x:positions[id(x)]))
        ref,=[r for r in table('probe-gallery-audit') if r['arm']=='cyclic' and
              r['role']=='cal' and int(r['fold'])==fold]
        base=np.array([float(ref['t']),float(ref['h'])])
        configs={'cyclic':(0,{():base})}
        for depth,name in enumerate(['pool','category','thin']):
            cells=grouped(data,depth)
            for factor in [200,100]:
                gates,budget,best=train(cells,factor)
                for tag,weight in [('direct',1.),('half',.5)]:
                    arm=f'{name}_{factor}_{tag}'
                    chosen={k:weight*g+(1-weight)*base for k,g in gates.items()}
                    configs[arm]=depth,chosen
                    count=unknown=violations=0
                    for k,v in cells.items():
                        hit,err,counts=apply(v,chosen[k])
                        count+=hit.sum()
                        unknown+=err.sum()
                        violations+=int(counts['false_pairs']*100>=counts['pairs'])
                        fit.append(dict(fold=fold,arm=arm,category=k[0] if depth else 'all',
                            thin=k[1] if depth==2 else 'all',t=chosen[k][0],h=chosen[k][1],
                            budget=budget,**counts))
                    if weight==1:
                        assert count==best and unknown<=budget and not violations
        tests=dict(blocks(panels,shift))
        for arm,(depth,gates) in configs.items():
            totals=defaultdict(lambda:defaultdict(int))
            sources=defaultdict(set)
            for k,v in tests.items():
                cat,h,start,scope=k
                gate=gates.get(k[:depth],base)
                hit,err,counts=apply(v,gate)
                old,bad,_=apply(v,base)
                for field,value in counts.items():
                    totals[cat,start,scope][field]+=value
                if scope=='all':
                    ids=v[-1]
                    for flag,ix in [('seen',v[4]),('accepted',err)]:
                        for group in [(cat,h),(cat,'all')]:
                            sources[group,flag].update(ids[ix])
                    logs.append(dict(fold=fold,arm=arm,category=cat,thin=h,start=start,
                        gained=(hit&~old).sum(),lost=(~hit&old).sum(),added=(err&~bad).sum(),
                        prevented=(~err&bad).sum(),**counts))
            for (cat,start,scope),counts in totals.items():
                if arm=='cyclic':
                    r,=[r for r in prior if r['category']==cat and int(r['fold'])==fold and
                        int(r['start'])==start and r['scope']==scope]
                    assert all(int(r[key])==v for key,v in counts.items())
                rows.append(dict(fold=fold,arm=arm,category=cat,start=start,scope=scope,**counts))
            for (group,flag),values in sources.items():
                if flag=='seen':
                    cat,h=group
                    identities.append(dict(fold=fold,arm=arm,category=cat,thin=h,absent_ids=len(values),
                                          accepted_ids=len(sources[group,'accepted'])))
        print(fold,len(rows),flush=True)
    assert len(rows)==64*13
    for name,values in [('',rows),('-paired',logs),('-fit',fit),('-ids',identities)]:
        save(ROOT/f'fit-rectangles{name}.csv',values)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
