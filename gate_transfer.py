"""Separate threshold decisions from winner identity changes."""
from mixed_codec import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                         audit,threadpool_limits,load_inputs,candidate_scores,
                         measurements,query_offsets,outcomes,generate,branch,prepare)
from physical_transfer import MASK


def matrices():
    bank={}
    memo={}
    bases={}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,None,{'setup32'}))['setup32']
    bounds=prepare(old)[0]['majority'][0]
    for mode in ['PP16','GP16']:
        selector=branch(mode,bases)
        metric='twins-enum-mean'
        source=load_inputs(True,True,selector,palettes=tables,
                           palette_metric=metric,local_detail=np.zeros((1680,4)),
                           dual=('original',0,None,memo),row_bounds=(bounds,True))
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
            scores=[]
            for data,(pack,values) in zip([ca,ev],packs):
                q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
                off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
                s=adjust(masked(model,data),.25*off['maximum'])
                scores.append(np.where(data[1],s-.25*q[:,None],s))
            bank[i,mode]=scores
    return bank


def settings(cal):
    values=[]
    for b in cal:
        _,u,p=measurements([v[:2] for v in b])
        top,gap=u[:2]
        assert not ((top>MASK)&(gap>1e6)).any()
        values.append((p,top+.5*gap,gap>0))
    keep=[(values[0][0]>MASK)&(values[1][0]>MASK),values[0][2]&values[1][2]]
    stats=[]
    for b,v in zip(cal,values):
        first=[b[0][:2]]
        t=np.nextafter(np.sort(measurements(first)[2])[-25],np.inf)
        h=gates(first,.5)[1]
        pair,confidence=[a[ok] for a,ok in zip(v,keep)]
        mu=np.array([pair.mean(),confidence.mean()])
        sd=np.array([pair.std(),confidence.std()])
        stats.append((np.array([t,h]),mu,sd))
    def align(x,y):
        cutoff,mu,sd=x
        target,center,scale=y
        good=(sd>0)&(scale>0)&np.isfinite(sd+scale+center+mu)
        result=target.copy()
        result[good]=center[good]+scale[good]*(cutoff[good]-mu[good])/sd[good]
        return result
    for j,(native,mu,sd) in enumerate(stats):
        assert np.allclose(align(stats[j],stats[j]),native,rtol=0,atol=1e-12)
        diag=dict(pair_count=keep[0].sum(),confidence_count=keep[1].sum(),
                  unique=values[j][2].sum(),pair_mean=mu[0],pair_sd=sd[0],
                  confidence_mean=mu[1],confidence_sd=sd[1])
        yield j,'native',native,diag
        for key,other in [('direct',stats[1-j][0]),('aligned',align(stats[1-j],stats[j]))]:
            yield j,key,other,diag
            yield j,key+'-mid',(native+other)/2,diag


def confusion(i,original,pairs,switches):
    (a,x),(b,y)=original
    shift=np.arange(140)[:,None]
    source=(shift+22+np.arange(236)//2)%140
    side=np.broadcast_to(np.arange(236)%2,source.shape)
    tables=[]
    for error,win in original:
        counts=np.zeros((140,140,2),int)
        np.add.at(counts,(source[error],win[error],side[error]),1)
        assert counts.sum()==error.sum()
        tables.append(counts)
    for u,v in zip(*np.nonzero((tables[0]+tables[1]).sum(2))):
        n=min(22,abs(u-v),140-abs(u-v))
        assert n>0
        for d in [0,1]:
            p,g=[z[u,v,d] for z in tables]
            assert max(p,g)<=n
            pairs.append(dict(panel=i,source=u,target=v,angle=90 if not d else 270,
                              opportunities=n,pp=p,gp=g,pp_rate=p/n,gp_rate=g/n))
    both=a&b
    for scope,n in [('first',1),('all',140)]:
        def count(mask):
            return int(mask[:n].sum())
        switches.append(dict(panel=i,scope=scope,pp=count(a),gp=count(b),added=count(b&~a),
                             removed=count(a&~b),common=count(both),switched=count(x!=y),
                             switched_common=count(both&(x!=y)),switched_added=count(b&~a&(x!=y)),
                             switched_removed=count(a&~b&(x!=y))))


def run():
    bank=matrices()
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'mixed-codec.csv').open())}
    rows=[]
    pairs=[]
    switches=[]
    modes=['PP16','GP16']
    for i in range(3):
        cal=[trials(bank[i,m][0],140) for m in modes]
        cuts=list(settings(cal))
        original=[]
        for j,name,(t,h),diag in cuts:
            mode=modes[j]
            block=trials(bank[i,mode][1],140)
            hit,err,detail=outcomes(block,t,h)
            win=np.where(detail[2][:,44:]>detail[3][:,44:],
                         (np.arange(140)[:,None]+detail[1][:,44:,-1])%140,-1)
            if name=='native':
                original.append((err,win))
                base,ref=err,hit
            assert np.array_equal(win,original[j][1])
            for scope,n in [('first',1),('all',140)]:
                c=audit(cal[j][:n],'sum',t,h)
                d=audit(block[:n],'sum',t,h)
                old=prior[mode,scope,str(i)]
                assert d['rank']==int(old['rank'])
                if name=='native':
                    assert all(d[k]==int(old[k]) for k in d)
                    assert np.allclose([t,h],[float(old['t']),float(old['h'])],rtol=0,atol=1e-10)
                assert hit[:n].sum()==d['correct'] and err[:n].sum()==d['unknown']
                d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                         added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
                rows.append(dict(mode=mode,rule=name,scope=scope,panel=i,t=t,h=h,
                                 cal_unknown=c['unknown'],cal_pairs=c['false_pairs'],**diag,**d))
        confusion(i,original,pairs,switches)
    save(ROOT/'gate-transfer.csv',rows)
    save(ROOT/'gate-transfer-pairs.csv',pairs)
    save(ROOT/'gate-transfer-switches.csv',switches)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
