"""Learn global maps from other objects while keeping the patch block fixed."""
from patch_product import (np,ROOT,BASE,save,csv,development_ids,threadpool_limits,
                           build,frames,subset,train,masked,gates,gallery,trials,
                           audit,normalize,moments,centered,encode)
from nuisance import transform


def estimate(ref,groups,ids,panel,fold,stats,width=64):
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
        assert rank>=width
        u,s,_=np.linalg.svd(white@vec[:,-width:],full_matrices=False)
        result['discriminant'][key]=((u*s)@u.T).astype('f')
        stats.append(dict(panel=panel,fold=fold,branch=key,objects=len(ids),views=valid.sum(),
                          rank=rank,width=width,starts=len(groups),boundary=val[-width],gap=val[-width]-val[-width-1],lambda1=val[-1],
                          within_trace=np.trace(w),between_trace=np.trace(b),map_bytes=white.size*4))
    return result


def summary(data,model):
    scores=masked(model,data)
    valid=data[1]
    pos=np.arange(len(scores))[:,None]//2==np.arange(scores.shape[1])
    return scores[valid&pos],scores[valid&~pos]


def variants(ref,groups,ids,i,j,stats):
    def branch(width,inputs):
        return estimate(ref,inputs,ids,i,j,stats,width)['discriminant']
    both=branch(64,groups)
    return dict(discriminant=both,four=branch(64,groups[:1]),
                dino={'low':both['low']},siglip={'sig':both['sig']},
                small=branch(32,groups),large=branch(88,groups))


def redundancy(pack,mode,panel,rows):
    base=pack[-1]
    for branch,sl in [('low',slice(0,20)),('sig',slice(20,32))]:
        bits=np.unpackbits(base[base.any(1),sl],axis=1).astype(float)
        centered_bits=bits-bits.mean(0)
        gram=centered_bits.T@centered_bits
        rows.append(dict(mode=mode,panel=panel,branch=branch,records=len(bits),bits=bits.shape[1],
                         constant=(gram.diagonal()==0).sum(),ones=bits.mean(),
                         participation=np.trace(gram)**2/(gram**2).sum()))


def main(follow=False,observer=None,head_review=None):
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
    prefix='invariant-axes' if follow else 'invariant'
    before={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'invariant.csv').open())} if follow else {}
    bits_log=[]
    rows=[]
    stats=[]
    drift=[]
    modes=['original','matched','within','total','discriminant']
    estimator=estimate
    if follow:
        modes=['matched','discriminant','four','dino','siglip','small','large']
        estimator=variants
    if observer is not None or head_review is not None:
        assert follow
        modes=['matched','discriminant','four']
        def estimator(ref,groups,ids,i,j,stats):
            return {k:estimate(ref,g,ids,i,j,stats)['discriminant']
                    for k,g in [('four',groups[:1]),('discriminant',groups)]}
    for i in range(3):
        test,learn,cal=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
        refs=learn[old['valid'].reshape(-1,4)[learn].all(1)][:12]
        learn=np.setdiff1d(learn,refs)
        assert len(np.unique(np.concatenate([test,learn,cal,refs])))==420
        ref=subset(source,frames(refs))
        values=centered(pools,frames(refs),tokens['count'])
        expected={}

        control={}
        def part(g,maps=None,label=None):
            idx=frames(g)
            pack=build(ref,source,idx,cache,maps)
            data,bits=encode(pack,values[idx])
            if maps is None:
                expected[tuple(g)]=bits
            else:
                assert np.array_equal(bits,expected[tuple(g)])
            if maps is None:
                control[tuple(g)]=pack[-1]
            else:
                for key,sl,offset in [('low',slice(0,20),56),('sig',slice(20,32),57)]:
                    if key not in maps:
                        baseline=control[tuple(g)]
                        assert np.array_equal(pack[-1][:,sl],baseline[:,sl])
                        assert np.array_equal(pack[-1][:,offset],baseline[:,offset])
            if label:
                redundancy(pack,label,i,bits_log)
            return data

        fit={m:[] for m in modes}
        if not follow:
            fit['original']=[part(learn)]
        for j,held in enumerate(np.split(learn,4)):
            other=np.setdiff1d(learn,held)
            assert len(other)==96 and not np.intersect1d(held,other).size
            fit['matched'].append(part(held))
            for k,m in estimator(ref,groups,other,i,j,stats).items():
                fit[k].append(part(held,m))
        final=estimator(ref,groups,learn,i,'all',stats)
        for mode in modes:
            model=train(fit[mode])
            ca,ev=[part(g,final.get(mode),mode if follow and g is test else None) for g in (cal,test)]
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            block=trials(masked(model,ev),140)
            if observer is not None and mode!='matched':
                observer(mode,i,gallery(masked(model,ca),0),block,t,h)
            if head_review is not None and mode!='matched':
                head_review(mode,i,fit[mode],ca,ev,model)
            for stage,parts in [('fit',fit[mode]),('cal',[ca]),('test',[ev])]:
                pos,neg=map(np.concatenate,zip(*(summary(d,model) for d in parts)))
                drift.append(dict(mode=mode,panel=i,stage=stage,genuine=len(pos),wrong=len(neg),
                                  positive_mean=pos.mean(),negative_mean=neg.mean(),wrong99=np.quantile(neg,.99)))
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if follow and mode in ['matched','discriminant']:
                    assert all(d[key]==int(before[mode,scope,str(i)][key]) for key in d)
                if mode=='original':
                    assert all(d[key]==int(prior[scope,str(i)][key]) for key in d)
                assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        print('done',i,flush=True)
    if observer is not None or head_review is not None:
        return
    for mode in modes:
        for scope in ['first','all']:
            group=[r for r in rows if r['scope']==scope and r['mode']==mode]
            assert len(group)==3
            pooled={key:sum(r[key] for r in group) for key in d}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**pooled))
            print(mode,scope,pooled['correct'],pooled['rank'],pooled['unknown'],pooled['false_pairs'])
    if follow:
        save(ROOT/'invariant-axes-bits.csv',bits_log)
    save(ROOT/(prefix+'.csv'),rows)
    save(ROOT/(prefix+'-maps.csv'),stats)
    save(ROOT/(prefix+'-drift.csv'),drift)


if __name__=='__main__':
    with threadpool_limits(1):
        import sys
        main('--axes' in sys.argv)
