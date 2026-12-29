"""Score the same packed object with fixed setup side probes."""
from warp import (np,ROOT,BASE,save,csv,threadpool_limits,build,frames,subset,train,
                  masked,gates,gallery,trials,audit,moments,centered,encode,estimate,
                  samples,optimize,ties,split,development_ids,outcomes)
from stripes import compare_panel
from words import encode as histogram
from robust import scales,remap
from physical_transfer import MASK
from time import perf_counter


def candidate_scores(pack,values,support,patch,model,scale,return_scores=False):
    m,_,_,_,_,r=pack
    _,q,p,v,ok,_=support
    if values.shape[1] in (16,24,32,48) or m.get('palette_metric','').startswith('twins-'):
        pair,_=histogram((m,q,p,v,ok,r),values,patch)
    else:
        signs=np.packbits(values[::2].reshape(-1,2,96).mean(1)>=0,axis=1)
        (x,valid),b=compare_panel((m,q,p,v,ok,r),{},-1,False,signs)
        sim=patch.astype(float)@(np.unpackbits(b,axis=1)*2.-1).T/np.sqrt(96)
        pair=np.dstack([x,sim]),valid
    data=remap(pair,'log',scale)
    valid=data[1]
    scores=model(data) if callable(model) else masked(model,data)
    if return_scores:
        return scores,valid
    assert scores.shape==(24,len(r))
    n=valid.sum(0)
    safe=np.where(valid,scores,0.)
    ordered=np.sort(scores,axis=0)
    offsets=dict(mean=safe.sum(0)/n.clip(1),maximum=ordered[-1],top4=ordered[-4:].mean(0))
    for a in offsets.values():
        a[n<4]=0
    return offsets,n


def load_inputs(expand=False,with_gallery=False,selector=None,with_fit=False,palettes=None,palette_metric=None,splitter=split,local_detail=None,decode_steps=None,dino=None,dual=None,row_bounds=None,breadth=False,fold_hook=None,appearance=None):
    old=np.load(ROOT/'physical.npz')
    cache=dict(np.load(ROOT/'native-image.npz'))
    if appearance is not None:
        assert cache['p'].shape==appearance.shape
        assert np.array_equal(cache['valid'],appearance[:,0,0]>0)
        cache['p']=appearance
    if row_bounds is not None:
        bounds,extra_rows=row_bounds
        assert bounds.shape==cache['v'][:,:2].shape
        assert np.all((bounds>=0)&(bounds<=1)) and np.all(bounds[:,0]<=bounds[:,1])
        cache['v'][:,:2]=bounds
    if local_detail is not None:
        assert local_detail.shape==cache['v'][:,2:].shape
        assert np.all((local_detail>=0)&(local_detail<=1))
        cache['v'][:,2:]=local_detail
    tok=dict(np.load(ROOT/'words-12.npz')) if palettes is None else old
    warp=dict(np.load(ROOT/'warp.npz'))
    ids=old['ids']
    assert set(ids.ravel())==set(development_ids())
    assert all(np.array_equal(c['ids'],ids) for c in [cache,tok,warp])
    if dino is not None:
        for label,source,key in [('native',cache,'low'),('thin',warp,'thin_low'),('wide',warp,'wide_low')]:
            assert source[key].shape==dino[label].shape
            source[key]=dino[label]
    if palettes is None:
        pools=moments(tok)['mean']
    raw=dict(low=cache['low'],sig=cache['sig'],lab=cache['p'][:,:,:4].reshape(-1,16))
    variants=[raw]+[dict(raw,low=warp[k+'_low'],sig=warp[k+'_sig']) for k in ['thin','wide']]
    if dual is not None:
        branch,suffix_bits,local_source,memo=dual
        if local_source is not None:
            alt=[dict(v,low=local_source[k]) for v,k in zip(variants,['native','thin','wide'])]
    for i in range(3):
        test,learn,cal,refs=splitter(old,i)
        ref=subset(raw,frames(refs))
        values=centered(pools,frames(refs),tok['count']) if palettes is None else palettes[i]
        def make_pack(group):
            packed=build(ref,raw,frames(group),cache,mapping,projections)
            if row_bounds is not None:
                assert palette_metric.startswith('twins-')
                packed=(dict(packed[0],extra_rows=extra_rows),*packed[1:])
                r=packed[-1]
                good=r.any(1)
                codes=np.rint(255*bounds[frames(group)[::2]].reshape(-1,2,2).mean(1))
                assert np.array_equal(r[good,58:60],codes[good])
            if breadth:
                assert row_bounds is not None and extra_rows and local_detail is not None
                digits=np.rint(15*local_detail[frames(group)[::2],:3].reshape(-1,2,3).mean(1))
                r[good,60:63]=digits[good]
                packed=(dict(packed[0],breadth=breadth,levels=levels),*packed[1:])
            if palette_metric is not None:
                assert palettes is not None
                packed=(dict(packed[0],palette_metric=palette_metric),*packed[1:])
            if decode_steps is not None:
                from sign_decode import projector
                model_data=dict(packed[0],decode_steps=decode_steps)
                for key,w in [('low',160),('sig',96)]:
                    model_data[key+'_span']=projector(model_data[key+'_proj'][:,:w])
                packed=(model_data,*packed[1:])
            if dual is not None and suffix_bits:
                from dual_score import merge
                aux=build(alt_ref,alt[0],frames(group),cache,alt_map,projections) if local_source is not None else None
                packed=merge(packed,aux,suffix_bits,branch)
            return packed
        bank=[]
        packs=[]
        for held in [*np.split(learn,4),None]:
            other=learn if held is None else np.setdiff1d(learn,held)
            def maps(name,setup,inputs):
                key=(name,i,tuple(refs),tuple(other))
                if dual is not None and key in memo:
                    return memo[key]
                result=estimate(setup,[(v,cache) for v in inputs],other,i,0,[])['discriminant']
                if dual is not None:
                    memo[key]=result
                return result
            mapping=maps('cls',ref,variants)
            if dual is not None and local_source is not None:
                alt_ref=subset(alt[0],frames(refs))
                alt_map=maps(branch,alt_ref,alt)
            projections=None if selector is None else selector(i,held,other,ref,raw,cache,mapping,test)
            levels=None
            if breadth in ('learned','nested'):
                from levels import fit as fit_levels
                excluded=np.r_[refs,test,cal] if held is None else np.r_[refs,test,cal,held]
                assert not np.intersect1d(other,excluded).size
                assert len(other)==(128 if held is None else 96)
                if dual is not None and 'level_logs' in memo:
                    from nested_levels import gather,learn as learn_levels
                    lookup=(breadth,i,tuple(other),tuple(refs))
                    if lookup not in memo:
                        if breadth=='nested':
                            records,rank=gather(ref,raw,cache,variants,other,i)
                        else:
                            records=build(ref,raw,frames(other),cache,mapping,projections)[-1]
                            rank=''
                        memo[lookup]=learn_levels(lookup,records,rank,memo['level_logs'])
                    levels=memo[lookup]
                else:
                    assert breadth=='learned'
                    records=build(ref,raw,frames(other),cache,mapping,projections)[-1]
                    levels=fit_levels(records)
            for g in ([held] if held is not None else [cal,test]):
                ix=frames(g)
                pack=make_pack(g)
                encoder=encode if palettes is None else histogram
                local=values[ix]
                if held is not None and isinstance(palettes,dict):
                    local=palettes[i,tuple(held)]
                if fold_hook is not None and held is not None:
                    assert not np.intersect1d(held,np.r_[other,refs,cal,test]).size
                    fold_hook(i,held,ref,raw,mapping,pack,local)
                bank.append(encoder(pack,local)[0])
                if held is None:
                    packs.append((pack,values[ix]))
        scale=scales(bank[:4]).clip(1)
        *fit,ca,ev=[remap(part,'log',scale) for part in bank]
        base=train(fit)
        groups=samples(fit,base[2])
        x,w,q,g=groups[True]
        weight=1/np.bincount(q)[q]
        groups[True]=x,weight/weight.sum(),q,g
        model=optimize(groups,base,{False:.05,True:.30},{},by_id=True)
        width=np.log(warp['width'][test].clip(1))
        large=abs(width[:,1::2]-width[:,::2].mean(1,keepdims=True))>=np.log(2)
        eligible=ev[1][np.arange(280),np.arange(280)//2].reshape(140,2)
        flags=(large&eligible)[(np.arange(140)[:,None]+np.arange(22))%140].reshape(140,44)
        support=make_pack(refs)
        patch=values[frames(refs)[1::2]]
        if expand:
            cohorts={'setup':(support,patch)}
            for key,g in [('small',learn[::8]),('all',learn)]:
                assert not np.intersect1d(g,np.r_[refs,cal,test]).size
                cohorts[key]=(make_pack(g),values[frames(g)[1::2]])
            if with_gallery:
                result=i,model,scale,ca,ev,flags,packs,cohorts,values[frames(learn)]
                yield result+(fit,) if with_fit else result
            else:
                yield i,model,scale,ca,ev,flags,packs,cohorts
        else:
            yield i,model,scale,ca,ev,flags,packs,support,patch


def adjust(s,a):
    return np.where(s>MASK,s-a[None],MASK)


def winners(block):
    return np.stack([np.vstack([a,b]).argmax(1) for a,b,_,_ in block])


def run():
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'warp-risk.csv').open()) if r['mode']=='id30'}
    rows=[]
    costs=[]
    for i,model,scale,ca,ev,flags,packs,support,patch in load_inputs():
        _,q,p,v,ok,_=support
        size=sum(a.nbytes for a in [q['low'],q['sig'],p,v,ok,patch])
        assert ok.all()
        raw=[masked(model,d) for d in [ca,ev]]
        offsets=[]
        for label,(pack,values) in zip(['cal','test'],packs):
            start=perf_counter()
            offset,n=candidate_scores(pack,values,support,patch,model,scale)
            secs=perf_counter()-start
            offsets.append(offset)
            good=pack[-1].any(1)
            costs.append(dict(panel=i,stage=label,shared_bytes=size,valid=good.sum(),fallback=(n[good]<4).sum(),
                              min_probes=n[good].min(),seconds=secs))
        modes=[('none',0.)]+[(name,w) for name in offsets[0] for w in (.25,.5)]
        for name,w in modes:
            c,e=raw if not w else [adjust(s,w*a[name]) for s,a in zip(raw,offsets)]
            t,h=gates([gallery(c,0)[:2]],.5)
            block=trials(e,140)
            hit,unknown,_=outcomes(block,t,h)
            top=winners(block)
            if not w:
                ref=hit,unknown,top
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                if not w:
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                d.update(swaps=(top!=ref[2])[:n].sum(),gained=(hit&~ref[0])[:n].sum(),
                         lost=(ref[0]&~hit)[:n].sum(),added=(unknown&~ref[1])[:n].sum(),
                         removed=(ref[1]&~unknown)[:n].sum())
                rows.append(dict(mode=name,weight=w,scope=scope,panel=i,t=t,h=h,**d))
        print('done',i,flush=True)
    for name,w in modes:
        for scope in ['first','all']:
            group=[r for r in rows if (r['mode'],r['weight'],r['scope'])==(name,w,scope)]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[6:]}
            rows.append(dict(mode=name,weight=w,scope=scope,panel='pooled',t='',h='',**d))
            print(name,w,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'])
    save(ROOT/'candidate.csv',rows)
    save(ROOT/'candidate-cost.csv',costs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
