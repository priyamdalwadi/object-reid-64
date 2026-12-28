"""Enrollment-only appearance uncertainty for the physical matcher."""
from turn_cnn import (np,ROOT,BASE,save,csv,threadpool_limits,build,frames,subset,train,
                      masked,gates,gallery,trials,audit,moments,centered,encode,estimate,
                      samples,optimize,ARMS,ties,split,development_ids)
from stripes import compare_panel
from record64 import normalize
from invariant import summary


def packed(pack,v,p):
    e=v[::2].reshape(-1,2,96).mean(1)
    patch=np.packbits(e[:,:48]>=0,axis=1)
    raw=p[::2][:,[0,3]].astype(float)
    spread=np.abs(raw[::2]-raw[1::2]).mean(1)
    code=np.hstack([patch,1+np.rint(spread).astype('u1')])
    (x,ok),decoded=compare_panel(pack,{},-1,False,code)
    good=pack[-1].any(1)
    assert np.array_equal(decoded[good],code[good]) and not decoded[~good].any()
    assert (decoded[good,6:]>0).all()
    bits=np.unpackbits(decoded[:,:6],axis=1)
    sim=normalize(v[1::2,:48].astype(float))@(bits*2.-1).T/np.sqrt(48)
    assert x.shape[-1]==11
    return np.dstack([x,sim]),ok,(decoded[:,6:].astype(float)-1).clip(0),code


def regression(x,ok,s):
    row=np.arange(len(x))
    valid=ok[row,row//2].reshape(-1,2)
    y=x[row,row//2,5:11].reshape(-1,2,6)
    use=valid.any(1)
    y=((y*valid[:,:,None]).sum(1)/valid.sum(1)[:,None].clip(1))[use]
    z=np.log1p(s[use])
    assert len(z)
    mu=z.mean(0)
    sd=z.std(0)
    sd[sd==0]=1
    a=(z-mu)/sd
    weight=np.linalg.solve(a.T@a+.2*len(z)*np.eye(6),a.T@(y-y.mean(0)))
    return weight/sd[:,None],y.mean(0)-mu/sd@weight


def variants(pack,v,p,model,diag):
    base,bits=encode(pack,v)
    x,ok,s,code=packed(pack,v,p)
    assert np.array_equal(bits[:,:48],np.unpackbits(code[pack[-1].any(1),:6],axis=1))
    assert np.array_equal(base[0][:,:,:-1],x[:,:,:-1])
    code[:,6:]=0
    (pad,valid),decoded=compare_panel(pack,{},-1,False,code)
    assert np.array_equal(ok,valid) and np.array_equal(pad,x[:,:,:-1])
    assert not decoded[:,6:].any()
    signs=np.unpackbits(decoded[:,:6],axis=1)*2.-1
    sim=normalize(v[1::2,:48].astype(float))@signs.T/np.sqrt(48)
    assert np.array_equal(sim,x[:,:,-1])
    out=dict(original=base,padded=(np.dstack([pad,sim]),valid),raw=(x,ok))
    d=np.expm1(x[:,:,5:11])
    delta=d-.5*s[None]
    pred=np.log1p(s)@model[0]+model[1]
    diag.update(missing=int(sum(~ok.any(0))),clipped=int((delta[ok]<-1e-9).sum()),terms=d[ok].size)
    for mode,value in [('half',np.log1p(delta.clip(0))),
                       ('log',x[:,:,5:11]-.5*np.log1p(s)[None]),
                       ('ridge',x[:,:,5:11]-pred[None])]:
        changed=x.copy()
        changed[:,:,5:11]=value
        out[mode]=changed,ok
    return out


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
    stats=[]
    drift=[]
    for i in range(3):
        test,learn,cal,refs=split(old,i)
        ref=subset(source,frames(refs))
        values=centered(pools,frames(refs),tok['count'])
        bank={}
        for j,held in enumerate([*np.split(learn,4),None]):
            other=learn if held is None else np.setdiff1d(learn,held)
            maps=estimate(ref,[(source,cache)],other,i,j,[])['discriminant']
            def inputs(g):
                ix=frames(g)
                return build(ref,source,ix,cache,maps),values[ix],cache['p'][ix]
            model=regression(*packed(*inputs(other))[:3])
            for g in ([held] if held is not None else [cal,test]):
                assert not np.intersect1d(other,g).size
                diag=dict(panel=i,fold=j,role='held' if held is not None else 'cal' if g is cal else 'test')
                for k,v in variants(*inputs(g),model,diag).items():
                    bank.setdefault(k,[]).append(v)
                stats.append(diag)
        for mode,parts in bank.items():
            fit=parts[:4]
            ca,ev=parts[4:]
            base=train(fit)
            model=optimize(samples(fit,base[2]),base,ARMS['neg5'],{})
            for stage,data in [('cal',ca),('test',ev)]:
                pos,neg=summary(data,model)
                drift.append(dict(mode=mode,panel=i,stage=stage,genuine=pos.mean(),
                                  impostor=neg.mean(),wrong99=np.quantile(neg,.99)))
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            score=masked(model,ev)
            if mode=='padded':
                control=(t,h,score)
            if mode=='raw':
                assert (t,h)==control[:2] and np.array_equal(score,control[2])
            block=trials(score,140)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d['ties']=ties(block[:n])
                if mode=='original':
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
    save(ROOT/'spread.csv',rows)
    save(ROOT/'spread-coverage.csv',stats)
    save(ROOT/'spread-drift.csv',drift)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
