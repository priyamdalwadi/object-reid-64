"""Crossed score audit and known-recall calibration under fixed raw floors."""
from conditional import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                         audit,threadpool_limits,load_inputs,candidate_scores,
                         measurements,query_offsets,selector_for,MASK,colors)
from cnn_frames import split


def summary(s,block,mode,train,panel):
    ix=np.arange(len(s))
    mate=s[ix,ix//2]
    other=s.copy()
    other[ix,ix//2]=MASK
    k,u,_=measurements([r[:2] for r in block])
    fields={'mate':mate,'closest':other.max(1),
            'genuine':(k[0]+.5*k[1])[k[3]],'unknown':(u[0]+.5*u[1])[u[1]>0]}
    row=dict(mode=mode,train=train,panel=panel)
    for key,v in fields.items():
        valid=v[v>MASK]
        row[key+'_count']=len(valid)
        for q in [10,15,50,90,99]:
            row[key+str(q)]=np.percentile(valid,q)
    return row


def settings(cal):
    first=[cal[0][:2]]
    t=np.nextafter(np.sort(measurements(first)[2])[-25],np.inf)
    k,_,_=measurements([r[:2] for r in cal])
    assert len(k[0])==6160
    eligible=k[3]&(k[0]>=t)
    conf=np.sort((k[0]+.5*k[1])[eligible])
    yield 'original',t,gates(first,.5)[1],0,len(conf)
    for target in (850,875,900):
        need=(6160*target+999)//1000
        h=conf[-need] if len(conf)>=need else -np.inf
        assert (conf>=h).sum()>=min(need,len(conf)) and (conf>h).sum()<need
        yield str(target),t,h,need,len(conf)


def compare(rows,prior,mode,train,order,c,e):
    cuts=list(settings(c))
    for role,block in [('cal',c),('eval',e)]:
        panel=(train+(1 if (role=='cal')==(order=='forward') else 2))%3
        for scope,n in [('first',1),('all',140)]:
            for name,t,h,need,total in cuts:
                d=audit(block[:n],'sum',t,h)
                if name=='original':
                    ref=d
                    if role=='eval' and order=='forward':
                        assert all(d[key]==int(prior[mode,scope,str(panel)][key]) for key in d)
                assert (d['rank'],d['false_pairs'])==(ref['rank'],ref['false_pairs'])
                if role=='cal' and n==140:
                    assert d['correct']>=min(need,total)
                rows.append(dict(mode=mode,train=train,order=order,role=role,panel=panel,
                                 scope=scope,rule=name,t=t,h=h,need=need,eligible=total,
                                 infeasible=int(need>total),**d))


def run():
    rows=[]
    stats=[]
    old=np.load(ROOT/'physical.npz')
    banks=dict(colors(old,[]))
    memo={}
    bases={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'chroma-height.csv').open())}
    for neural,selector in [('2026-gaussian',None),('eig-16',selector_for('eig',16,[],bases))]:
        for color in ('original','uniform'):
            tables=banks[color]
            mode=neural+'-'+color
            metric='twins-enum-mean' if color=='original' else 'twins-pooled-mean'
            source=load_inputs(True,True,selector,palettes=tables,
                               palette_metric=metric,local_detail=np.zeros((1680,4)),
                               dual=('original',0,None,memo))
            for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
                scores=[]
                for data,(pack,values) in zip([ca,ev],packs):
                    q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
                    off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
                    s=adjust(masked(model,data),.25*off['maximum'])
                    scores.append(np.where(data[1],s-.25*q[:,None],s))
                train=(i+1)%3
                test,learn,cal,refs=split(old,i)
                assert len(np.unique(old['ids'].ravel()[np.r_[test,learn,refs,cal]]))==420
                assert (np.r_[learn,refs]//140==train).all()
                blocks=[]
                for group,s in zip([cal,test],scores):
                    panel=group[0]//140
                    assert np.array_equal(group,np.arange(140)+panel*140)
                    assert not ((s>MASK).sum(1)==1).any()
                    block=trials(s,140)
                    blocks.append(block)
                    stats.append(summary(s,block,mode,train,panel))
                compare(rows,prior,mode,train,'forward',*blocks)
                compare(rows,prior,mode,train,'reverse',*blocks[::-1])
                print(mode,train,flush=True)
    assert len(rows)==384 and len(stats)==24
    save(ROOT/'coverage-gate.csv',rows)
    save(ROOT/'coverage-scores.csv',stats)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
