"""Learn global maps from other objects while keeping the patch block fixed."""
from patch_product import (np,ROOT,BASE,save,csv,development_ids,threadpool_limits,
                           build,frames,subset,train,masked,gates,gallery,trials,
                           audit,normalize,moments,centered,encode)
from nuisance import transform


def estimate(ref,groups,ids,panel,fold,stats):
    result={mode:{} for mode in ('within','total','discriminant')}
    idx=frames(ids)
    xs=[transform(ref,subset(src,idx),4,.5)[0] for src,cache in groups]
    valid=np.hstack([cache['valid'][idx].reshape(-1,4) for src,cache in groups])
    count=valid.sum(1)
    assert count.min()>0
    for key in ['low','sig']:
        blocks=[]
        for d in xs:
            x=d[key].astype(float)
            for j in [0,1]:
                x[j::2]-=ref[key][j::2].mean(0)
            blocks.append(normalize(x).reshape(len(ids),4,-1))
        views=np.concatenate(blocks,1)
        mu=(valid[:,:,None]*views).sum(1)/count[:,None]
        delta=(views-mu[:,None,:])*valid[:,:,None]/np.sqrt(count[:,None,None])
        delta=delta.reshape(-1,mu.shape[1])
        centered_mu=mu-mu.mean(0)
        w=delta.T@delta/len(ids)
        b=centered_mu.T@centered_mu/len(ids)
        for kind,c in [('within',w),('total',w+b)]:
            ridge=np.trace(c)/len(c)
            lam,v=np.linalg.eigh(c)
            scales=np.maximum(lam+ridge,1e-10)**-.5
            mat=(v*scales)@v.T
            result[kind][key]=mat.astype('f')
            if kind=='within':
                white=mat
        val,vec=np.linalg.eigh(white@b@white)
        rank=int(sum(val>val[-1]*1e-9))
        assert rank>=64
        u,s,_=np.linalg.svd(white@vec[:,-64:],full_matrices=False)
        result['discriminant'][key]=((u*s)@u.T).astype('f')
        stats.append(dict(panel=panel,fold=fold,branch=key,objects=len(ids),views=valid.sum(),
                          rank=rank,lambda64=val[-64],lambda1=val[-1],
                          within_trace=np.trace(w),between_trace=np.trace(b),map_bytes=white.size*4))
    return result


def summary(data,model):
    scores=masked(model,data)
    valid=data[1]
    pos=np.arange(len(scores))[:,None]//2==np.arange(scores.shape[1])
    return scores[valid&pos],scores[valid&~pos]


def main():
    old=np.load(ROOT/'physical.npz')
    tokens=dict(np.load(ROOT/'words-12.npz'))
    ids=old['ids']
    assert set(ids.ravel())==set(development_ids()) and np.array_equal(ids,tokens['ids'])
    pools=moments(tokens)['mean']
    groups=[]
    for start in (0,30,60):
        name=f'native-image-{start}.npz' if start else 'native-image.npz'
        c=dict(np.load(ROOT/name))
        assert np.array_equal(ids,c['ids']) and int(c.get('start',0))==start
        groups.append((dict(low=c['low'],sig=c['sig'],lab=c['p'][:,:,:4].reshape(-1,16)),c))
    source,cache=groups[0]
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'patch-product.csv').open())
           if r['mode']=='b12_mean'}
    rows=[]
    stats=[]
    drift=[]
    modes=['original','matched','within','total','discriminant']
    for i in range(3):
        test,learn,cal=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
        refs=learn[old['valid'].reshape(-1,4)[learn].all(1)][:12]
        learn=np.setdiff1d(learn,refs)
        assert len(np.unique(np.concatenate([test,learn,cal,refs])))==420
        ref=subset(source,frames(refs))
        values=centered(pools,frames(refs),tokens['count'])
        expected={}

        def part(g,maps=None):
            idx=frames(g)
            pack=build(ref,source,idx,cache,maps)
            data,bits=encode(pack,values[idx])
            if maps is None:
                expected[tuple(g)]=bits
            else:
                assert np.array_equal(bits,expected[tuple(g)])
            return data

        fit={'original':[part(learn)],'matched':[],'within':[],'total':[],'discriminant':[]}
        for j,held in enumerate(np.split(learn,4)):
            other=np.setdiff1d(learn,held)
            assert len(other)==96 and not np.intersect1d(held,other).size
            fit['matched'].append(part(held))
            for k,m in estimate(ref,groups,other,i,j,stats).items():
                fit[k].append(part(held,m))
        final=estimate(ref,groups,learn,i,'all',stats)
        for mode in modes:
            model=train(fit[mode])
            ca,ev=[part(g,final.get(mode)) for g in (cal,test)]
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            block=trials(masked(model,ev),140)
            for stage,parts in [('fit',fit[mode]),('cal',[ca]),('test',[ev])]:
                pos,neg=map(np.concatenate,zip(*(summary(d,model) for d in parts)))
                drift.append(dict(mode=mode,panel=i,stage=stage,genuine=len(pos),wrong=len(neg),
                                  positive_mean=pos.mean(),negative_mean=neg.mean(),wrong99=np.quantile(neg,.99)))
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='original':
                    assert all(d[key]==int(prior[scope,str(i)][key]) for key in d)
                assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        print('done',i,flush=True)
    for mode in modes:
        for scope in ['first','all']:
            group=[r for r in rows if r['scope']==scope and r['mode']==mode]
            assert len(group)==3
            pooled={key:sum(r[key] for r in group) for key in d}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**pooled))
            print(mode,scope,pooled['correct'],pooled['rank'],pooled['unknown'],pooled['false_pairs'])
    save(ROOT/'invariant.csv',rows)
    save(ROOT/'invariant-maps.csv',stats)
    save(ROOT/'invariant-drift.csv',drift)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
