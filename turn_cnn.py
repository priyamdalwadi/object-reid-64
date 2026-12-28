"""Compare frozen patch statistics and learned quarter-turn signs."""
from invariant import (np,ROOT,BASE,save,csv,threadpool_limits,build,frames,subset,train,
                       masked,gates,gallery,trials,audit,moments,centered,encode,estimate)
from tail_risk import samples,optimize,ARMS,ties
from cnn_frames import split,development_ids


def run():
    old=np.load(ROOT/'physical.npz')
    ids=old['ids'].ravel()
    cache=dict(np.load(ROOT/'native-image.npz'))
    tok=dict(np.load(ROOT/'words-12.npz'))
    assert set(ids)==set(development_ids())
    assert all(np.array_equal(c['ids'].ravel(),ids) for c in [cache,tok])
    pools=moments(tok)['mean']
    source=dict(low=cache['low'],sig=cache['sig'],lab=cache['p'][:,:,:4].reshape(-1,16))
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'tail-risk.csv').open())
           if r['mode']=='four' and r['arm']=='neg5'}
    rows=[]
    bits=[]
    for i in range(3):
        test,learn,cal,refs=split(old,i)
        ref=subset(source,frames(refs))
        baseline=centered(pools,frames(refs),tok['count'])
        bank={k:[] for k in ['patch','cnn4','cnn72']}
        for j,held in enumerate([*np.split(learn,4),None]):
            other=learn if held is None else np.setdiff1d(learn,held)
            targets=np.r_[refs,cal,test] if held is None else np.r_[refs,held]
            maps=estimate(ref,[(source,cache)],other,i,j,[])['discriminant']
            values={'patch':baseline}
            for views in [4,72]:
                d=np.load(ROOT/f'cnn-{i}-{j}-{views}.npz')
                assert np.array_equal(d['ids'],ids) and np.array_equal(d['targets'],targets)
                assert np.array_equal(d['train'],other) and not np.intersect1d(other,targets).size
                values[f'cnn{views}']=centered(d['result'],frames(refs),cache['valid'].astype(int))
            for g in ([held] if held is not None else [cal,test]):
                ix=frames(g)
                pack=build(ref,source,ix,cache,maps)
                for mode,v in values.items():
                    part,b=encode(pack,v[ix])
                    if mode=='patch':
                        anchor=part
                    assert np.array_equal(part[0][:,:,:-1],anchor[0][:,:,:-1])
                    assert np.array_equal(part[1],anchor[1])
                    bank[mode].append(part)
                    bits.append(dict(mode=mode,panel=i,fold=j,role='test' if g is test else 'cal' if g is cal else 'held',
                                     usable=len(b),ones=b.sum(),bits=b.size,constant=(np.ptp(b,axis=0)==0).sum(),
                                     duplicates=len(b)-len(np.unique(b,axis=0))))
        for mode,parts in bank.items():
            fit=parts[:4]
            ca,ev=parts[4:]
            base=train(fit)
            model=optimize(samples(fit,base[2]),base,ARMS['neg5'],{})
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            block=trials(masked(model,ev),140)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d['ties']=ties(block[:n])
                if mode=='patch':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        print('done',i,flush=True)
    for mode in bank:
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'])
    save(ROOT/'cnn-results.csv',rows)
    save(ROOT/'cnn-bits.csv',bits)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
