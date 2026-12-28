"""Aspect augmentation in fitting and inference."""
from extent import (np,ROOT,BASE,save,csv,threadpool_limits,build,frames,subset,train,masked,
                    gates,gallery,trials,audit,moments,centered,encode,estimate,samples,optimize,
                    ARMS,ties,split,development_ids,mapped,outcomes)
from record64 import normalize


def run(review=None):
    old=np.load(ROOT/'physical.npz')
    cache=dict(np.load(ROOT/'native-image.npz'))
    tok=dict(np.load(ROOT/'words-12.npz'))
    warp=dict(np.load(ROOT/'warp.npz'))
    ids=old['ids']
    assert set(ids.ravel())==set(development_ids())
    assert all(np.array_equal(c['ids'],ids) for c in [cache,tok,warp])
    pools=moments(tok)['mean']
    raw=dict(low=cache['low'],sig=cache['sig'],lab=cache['p'][:,:,:4].reshape(-1,16))
    variants=[raw]+[dict(raw,low=warp[k+'_low'],sig=warp[k+'_sig']) for k in ['thin','wide']]
    mean=dict(raw)
    for key in ['low','sig']:
        mean[key]=normalize(np.mean([v[key] for v in variants],axis=0))
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'extent.csv').open()) if r['mode']=='original'}
    rows=[]
    modes=dict(original=(raw,False),augment=(raw,True),average=(mean,False),both=(mean,True))
    for i in range(3):
        test,learn,cal,refs=split(old,i)
        values=centered(pools,frames(refs),tok['count'])
        reference=[]
        width=np.log(warp['width'][test].clip(1))
        large=abs(width[:,1::2]-width[:,::2].mean(1,keepdims=True))>=np.log(2)
        for mode,(source,aug) in modes.items():
            if review and mode not in ('original','augment'):
                continue
            ref=subset(source,frames(refs))
            bank=[]
            groups=[(x,cache) for x in (variants if aug else [source])]
            for j,held in enumerate([*np.split(learn,4),None]):
                other=learn if held is None else np.setdiff1d(learn,held)
                mapping=estimate(ref,groups,other,i,j,[])['discriminant']
                for g in ([held] if held is not None else [cal,test]):
                    assert not np.intersect1d(g,other).size
                    ix=frames(g)
                    pack=build(ref,source,ix,cache,mapping)
                    part,bits=encode(pack,values[ix])
                    if mode=='original':
                        reference.append((part,bits))
                    else:
                        anchor,previous=reference[len(bank)]
                        assert np.array_equal(previous,bits)
                        assert np.array_equal(part[1],anchor[1])
                        assert np.array_equal(part[0][:,:,2:],anchor[0][:,:,2:])
                    bank.append(part)
            *fit,ca,ev=mapped(bank,False)
            base=train(fit)
            model=optimize(samples(fit,base[2]),base,ARMS['neg5'],{})
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            block=trials(masked(model,ev),140)
            hit=outcomes(block,t,h)[0]
            if mode=='original':
                baseline=hit
            eligible=ev[1][np.arange(280),np.arange(280)//2].reshape(140,2)
            flags=(large&eligible)[(np.arange(140)[:,None]+np.arange(22))%140].reshape(140,44)
            if review and mode=='augment':
                review(i,fit,ca,ev,flags)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d['ties']=ties(block[:n])
                d.update(large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                if mode=='original':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                d.update(gained=(hit&~baseline)[:n].sum(),lost=(~hit&baseline)[:n].sum(),
                         large_gained=(hit&~baseline&flags)[:n].sum(),
                         large_lost=(~hit&baseline&flags)[:n].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        print('done',i,flush=True)
    if review:
        return
    for mode in modes:
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['large_hits'],d['large'])
    save(ROOT/'warp.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
