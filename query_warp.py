"""Query-only aspect ensembles with native 64-byte enrollments."""
from compact_bank import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                          audit,threadpool_limits,candidate_scores,measurements,
                          outcomes,weights,MASK)
from bank_shift import load_inputs,branch,extract,generate,frames,transform,split,subset
from candidate import train,samples,optimize


def features(gallery_pack,hist,probe,patch,variants,mapping,scale,compact=False):
    m=gallery_pack[0]
    if compact:
        params={k:m[k] for k in ('palette_metric','extra_rows')}
        params.update(bank_projected=True,pyramid={k:(True,16) for k in mapping})
        gallery_pack=(params,*gallery_pack[1:])
    neural=[]
    for idx,view in enumerate(variants):
        q={}
        for k,a in mapping.items():
            mu=m[k+'_mean']
            x=view[k]-mu
            if compact:
                w,b=a
                q[k]=x@np.multiply(w,b,dtype='f')
            else:
                q[k]=x@a+mu
                if idx==0:
                    assert np.array_equal(q[k],probe[1][k])
        query=(None,q,*probe[2:5],None)
        x,ok=candidate_scores(gallery_pack,hist,query,patch,lambda d:d[0],scale,True)
        assert np.isfinite(x).all()
        if idx==0:
            native,mask=x,ok
        else:
            assert np.array_equal(ok,mask) and np.array_equal(x[:,:,2:],native[:,:,2:])
        neural.append(x[:,:,:2])
    return native,mask,np.stack(neural)


def combine(data,rule):
    x,valid,neural=data
    if rule=='native':
        return x,valid
    return np.dstack([x,rule(neural,axis=0)]),valid


def refit(fit):
    base=train(fit)
    groups=samples(fit,base[2])
    x,w,q,g=groups[True]
    weight=1/np.bincount(q)[q]
    groups[True]=x,weight/weight.sum(),q,g
    return optimize(groups,base,{False:.05,True:.30},{},by_id=True)


def evaluate(head,bank,rule,predict=masked):
    return calibrate(corrected(head,bank,rule,predict))


def corrected(head,bank,rule,predict=masked):
    scores=[]
    for main,cand,query in bank:
        raw=predict(head,combine(main,rule))
        off=predict(head,combine(cand,rule)).max(0)
        off[cand[1].sum(0)<4]=0
        q=np.hstack([predict(head,combine(v,rule)) for v in query]).max(1)
        q[q==MASK]=0
        s=adjust(raw,.25*off)
        scores.append(np.where(main[1],s-.25*q[:,None],s))
    return scores


def calibrate(scores):
    c,e=scores
    first=[gallery(c,0)[:2]]
    t=np.nextafter(np.sort(measurements(first)[2])[-25],np.inf)
    h=gates(first,.5)[1]
    block=trials(e,140)
    return block,t,h


def run(observer=None,external=None,dino=None,inspect=None,bound_transform=None,relative=None):
    old=np.load(ROOT/'physical.npz')
    warp=dict(np.load(ROOT/'warp.npz'))
    assert np.array_equal(old['ids'],warp['ids'])
    if dino is not None:
        assert observer is not None and external is None
        for key in ('thin','wide'):
            warp[key+'_low']=dino[key]
    observe=None if external is None else external.palette
    if relative is None:
        appearance=pixels=None
        bounds,details,_=extract(old)
    else:
        ids,bounds,appearance,pixels=relative
        assert np.array_equal(ids,old['ids']) and bound_transform is None
        details={'native':np.zeros((len(bounds),4))}
    tables=dict(generate(old,None,{'setup32'},observe=observe,pixel_data=pixels))['setup32']
    if bound_transform is not None:
        assert observer is not None and external is None
        bounds=bound_transform(bounds)
    memo={}
    parts=[]
    context={}
    def collect(panel,held,ref,raw,mapping,pack,local):
        context.update(ref=ref,raw=raw)
        parts.append((pack,local,mapping,held))
    source=load_inputs(True,True,branch('PP16',{}),palettes=tables,
                       palette_metric='twins-enum-mean',row_bounds=(bounds,True),
                       fold_hook=collect,appearance=appearance,dino=dino,local_detail=details['native'],dual=('original',0,None,memo))
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'compact-bank.csv').open())
           if r['kind']=='int8' and r['mode']=='PP16-native' and r['rule']=='1'}
    rows=[]
    logs=[]
    for i,model,scale,ca,ev,flags,packs,cohorts,values in source:
        if inspect is not None:
            inspect(i,packs)
        test,learn,cal,refs=split(old,i)
        final=memo['cls',i,tuple(refs),tuple(learn)]
        def views(group):
            result=[]
            for prefix in ('','thin_','wide_'):
                data=warp if prefix else context['raw']
                raw=dict(context['raw'],**{k:data[prefix+k] for k in final})
                v,_=transform(context['ref'],subset(raw,frames(group)),4,.5)
                result.append({k:v[k][1::2] for k in final})
            return result
        assert np.array_equal(np.concatenate([p[-1] for p in parts]),learn)
        fit=[features(p,h,p,h[1::2],views(ids),m,scale) for p,h,m,ids in parts]
        params,_=weights([p[:3] for p in parts],'int8')
        bank=[]
        support,patch=cohorts['setup']
        setup=views(refs)
        for group,(pack,hist),orig in zip([cal,test],packs,[ca,ev]):
            side=views(group)
            main=features(pack,hist,pack,hist[1::2],side,final,scale)
            assert np.array_equal(main[0],orig[0]) and np.array_equal(main[1],orig[1])
            cand=features(pack,hist,support,patch,setup,final,scale)
            query=[features(p,h,pack,hist[1::2],side,m,scale,True)
                   for (p,h,_,_),m in zip(parts,params)]
            bank.append((main,cand,query))
        if external is not None:
            external.score(i,fit,bank,context['ref'],final,scale,packs[-1][0][0],
                           support,patch,setup,parts,params)
            parts.clear()
            continue
        if observer is not None:
            assert not np.intersect1d(learn,np.r_[test,cal,refs]).size
            observer(i,fit,bank,flags,warp['width'][learn])
            parts.clear()
            continue
        for label,v in zip(['native','thin','wide'],main[2]):
            for j,k in enumerate(['dino','siglip']):
                z=v[:,:,j][main[1]]
                logs.append(dict(panel=i,view=label,branch=k,pairs=len(z),saturated=(abs(z)==1).sum()))
        for rule in ('native',np.mean,np.max,np.min,np.ptp):
            label=rule if rule=='native' else rule.__name__
            if label in ('amax','amin'):
                label=label[1:]
            head=refit([combine(data,rule) for data in fit])
            if label=='native':
                assert np.array_equal(head[0],model[0]) and head[1]==model[1]
            block,t,h=evaluate(head,bank,rule)
            hit,err,info=outcomes(block,t,h)
            win=np.where(info[2]>info[3],info[1][:,:,-1],-1)
            if label=='native':
                ref,base,leader=hit,err,win
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if label=='native':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                         added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum(),
                         large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum(),
                         known_swaps=(leader[:n,:44]!=win[:n,:44]).sum(),
                         unknown_swaps=(leader[:n,44:]!=win[:n,44:]).sum())
                rows.append(dict(panel=i,rule=label,scope=scope,t=t,h=h,**d))
            print(i,label,d['correct'],d['unknown'],flush=True)
        parts.clear()
    if observer is not None or external is not None:
        return
    save(ROOT/'query-warp.csv',rows)
    save(ROOT/'query-warp-quality.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
