"""Split sensitivity with fixed test identities and ordered-pair audit."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     audit,threadpool_limits,load_inputs,candidate_scores,split,
                     measurements,query_offsets,outcomes,generate)


def mixture(old,i,parity):
    test,a,b=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
    valid=old['valid'].reshape(-1,4).all(1)
    def divide(group):
        pool=group[parity::2]
        refs=pool[valid[pool]][:6]
        return np.setdiff1d(pool,refs),group[1-parity::2],refs
    parts=[np.column_stack(pair).ravel() for pair in zip(divide(a),divide(b))]
    return test,*parts


def scores(old,parity):
    def roles(cache,i):
        groups=split(cache,i) if parity is None else mixture(cache,i,parity)
        assert list(map(len,groups))==[140,128,140,12]
        assert len(np.unique(cache['ids'].ravel()[np.concatenate(groups)]))==420
        assert np.array_equal(groups[0],np.arange(i*140,(i+1)*140))
        if parity is not None:
            for g in groups[1:]:
                assert (g[::2]//140==(i+1)%3).all() and (g[1::2]//140==(i+2)%3).all()
        return groups
    tables=dict(generate(old,[],{'setup24'},roles))['setup24']
    source=load_inputs(True,True,palettes=tables,palette_metric='log',splitter=roles)
    for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
        result=[]
        for data,(pack,values) in zip([ca,ev],packs):
            q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
            off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
            s=adjust(masked(model,data),.25*off['maximum'])
            result.append(np.where(data[1],s-.25*q[:,None],s))
        yield i,result


def run():
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'kernels.csv').open())
           if r['mode']=='setup24-log'}
    old=np.load(ROOT/'physical.npz')
    original=dict(scores(old,None))
    rows=[]
    pairs=[]
    ref={}
    for mode in ['original','swap','even','odd']:
        if mode=='original':
            bank=original
        elif mode=='swap':
            bank={}
            for j,(c,e) in original.items():
                i=(j+2)%3
                assert np.array_equal(split(old,j)[2],split(old,i)[0])
                assert np.array_equal(split(old,j)[0],np.sort(np.r_[split(old,i)[1],split(old,i)[3]]))
                bank[i]=(e,c)
        else:
            bank=dict(scores(old,int(mode=='odd')))
        for i,(c,e) in bank.items():
            cal=[gallery(c,0)[:2]]
            t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
            h=gates(cal,.5)[1]
            block=trials(e,140)
            hit,err,extra=outcomes(block,t,h)
            if mode=='original':
                ref[i]=hit,err
            old_hit,old_err=ref[i]
            shift,idx=np.nonzero(err)
            source=(shift+22+idx//2)%140
            target=(shift+extra[1][shift,44+idx,-1])%140
            counts=np.zeros((140,140,2),int)
            np.add.at(counts,(source,target,idx%2),1)
            assert counts.sum()==err.sum() and (source!=target).all()
            for a,b in zip(*np.nonzero(counts.sum(2))):
                n=min(22,abs(a-b),140-abs(a-b))
                assert max(counts[a,b])<=n
                pairs.append(dict(mode=mode,panel=i,source=a,target=b,plus=counts[a,b,0],
                                  minus=counts[a,b,1],opportunities_per_side=n,
                                  rate=counts[a,b].sum()/(2*n),reciprocal=int(counts[b,a].any())))
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='original':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                freq=np.bincount((140*source+target)[shift<n])
                d.update(gain=(hit&~old_hit)[:n].sum(),loss=(~hit&old_hit)[:n].sum(),
                         added=(err&~old_err)[:n].sum(),removed=(~err&old_err)[:n].sum(),
                         ordered=(freq>0).sum(),top5=np.sort(freq)[-5:].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],flush=True)
    save(ROOT/'role-shift.csv',rows)
    save(ROOT/'role-shift-pairs.csv',pairs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
