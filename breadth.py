"""Reallocate twelve appearance bits to coarse shape."""
from time import perf_counter
from mixed_codec import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                         ties,audit,threadpool_limits,load_inputs,candidate_scores,
                         measurements,query_offsets,outcomes,generate,branch)
from clean_bounds import cv2,load,development_ids,extrema


def extract(old):
    ids=old['ids'].ravel()
    assert set(ids)==set(development_ids())
    native=np.load(ROOT/'native-image.npz')
    assert np.array_equal(old['ids'],native['ids'])
    valid=native['valid']
    _,masks=load(ids)
    kernel=np.ones((3,3),'u1')
    banks={k:np.zeros((len(valid),4)) for k in ['native','pad','relative','region','absolute']}
    bounds=[]
    empty=0
    elapsed=0.
    for j,m in enumerate(masks.reshape(-1,144,192)):
        a=(cv2.filter2D(m,-1,kernel,borderType=cv2.BORDER_CONSTANT)>=5).astype('u1')
        if not a.any():
            a=m
        bounds.append(extrema(a))
        if not valid[j]:
            continue
        start=perf_counter()
        x,y,w,h=cv2.boundingRect(a)
        widths=a[y:y+h].sum(1)
        ix=((np.arange(h)+.5)*3/h).astype(int)
        counts=np.bincount(ix,minlength=3)
        means=np.bincount(ix,weights=widths,minlength=3)/counts.clip(1)
        empty+=(counts==0).sum()
        hull=np.zeros_like(a)
        cv2.fillConvexPoly(hull,cv2.convexHull(cv2.findNonZero(a)),1)
        assert not (a>hull).any()
        banks['relative'][j,:3]=means/widths.max()
        banks['region'][j,:3]=[a.sum()/(w*h),a.sum()/hull.sum(),np.log1p(w)/np.log(193)]
        banks['absolute'][j,:3]=np.log1p(means)/np.log(193)
        elapsed+=perf_counter()-start
    logs=[]
    for name,v in banks.items():
        assert (v>=0).all() and (v<=1).all()
        active=valid[::2].reshape(-1,2).all(1)
        digits=np.rint(15*v[::2,:3].reshape(-1,2,3).mean(1))[active]
        logs.append(dict(method=name,valid=valid.sum(),empty_thirds=empty,
                         eligible=active.sum(),lowest=(digits==0).sum(),highest=(digits==15).sum(),
                         all_features_us=elapsed*1e6/valid.sum()))
    return np.stack(bounds),banks,logs


def run(coarse=False,learned=False,nested=False):
    diag=[]
    prefix="levels" if learned else ("coarse" if coarse else "breadth")
    rows=[]
    memo={}
    if nested:
        prefix='nested-levels'
        memo['level_logs']=[]
        fitted={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'levels.csv').open())}
    bases={}
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,None,{'setup32'}))['setup32']
    bounds,banks,logs=extract(old)
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'mixed-codec.csv').open())}
    if learned:
        uniform={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'coarse.csv').open())}
    flag=np.zeros((3,140,140,2),bool)
    for r in csv.DictReader((BASE/'gate-transfer-pairs.csv').open()):
        if int(r['gp']):
            flag[int(r['panel']),int(r['source']),int(r['target']),int(int(r['angle'])==270)]=True
    for neural in ['PP16','GP16']:
        reference={}
        methods=['coarse' if coarse else True]
        if learned:
            methods.append('learned')
        if nested:
            methods=['learned','nested']
        cases=[('native',False)]+[(k,method) for method in methods for k in banks if k!='native']
        masks={}
        for key,layout in cases:
            use_levels=layout in ('learned','nested')
            detail_input=banks[key]
            suffix={'learned':'-fit-','nested':'-nested-'}.get(layout,'-')
            mode=neural+suffix+key
            selector=branch(neural,bases)
            source=load_inputs(True,True,selector,palettes=tables,palette_metric='twins-enum-mean',
                               local_detail=detail_input,breadth=layout,
                               dual=('original',0,None,memo),row_bounds=(bounds,True))
            for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
                if coarse:
                    from coarse_codec import diagnostics
                    levels=packs[1][0][0].get('levels')
                    assert (levels is not None)==use_levels
                    if key=='native':
                        masks[i]=ca[1],ev[1]
                    assert np.array_equal(ca[1],masks[i][0]) and np.array_equal(ev[1],masks[i][1])
                    diag.extend(diagnostics(mode,i,ev,packs[1][0][-1],levels,learned))
                scores=[]
                for data,(pack,values) in zip([ca,ev],packs):
                    q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
                    off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
                    s=adjust(masked(model,data),.25*off['maximum'])
                    scores.append(np.where(data[1],s-.25*q[:,None],s))
                c,e=scores
                cal=[gallery(c,0)[:2]]
                t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
                h=gates(cal,.5)[1]
                block=trials(e,140)
                hit,err,detail=outcomes(block,t,h)
                win=np.where(detail[2]>detail[3],detail[1][:,:,-1],-1)
                if key=='native':
                    reference[i]=hit,err,win
                old_hit,old_err,old_win=reference[i]
                shift,probe=np.nonzero(err)
                src=(shift+22+probe//2)%140
                dst=(shift+win[shift,44+probe])%140
                flagged=flag[i,src,dst,probe%2]
                if mode=='GP16-native':
                    assert flagged.all()
                assert ev[0].shape[2]==(14 if key=='native' else 17)
                if key=='pad':
                    assert not ev[0][:,:,11:14].any()
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    if key=='native':
                        assert all(d[k]==int(prior[neural,scope,str(i)][k]) for k in d)
                    d.update(flagged=flagged[shift<n].sum(),novel=(~flagged[shift<n]).sum())
                    d.update(known_flips=(win[:n,:44]!=old_win[:n,:44]).sum(),
                             unknown_flips=(win[:n,44:]!=old_win[:n,44:]).sum())
                    d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                    d.update(gain=(hit&~old_hit)[:n].sum(),loss=(~hit&old_hit)[:n].sum(),
                             added=(err&~old_err)[:n].sum(),removed=(~err&old_err)[:n].sum())
                    if learned and not use_levels:
                        assert all(d[k]==int(uniform[mode,scope,str(i)][k]) for k in d)
                    if nested and layout!='nested':
                        assert all(d[k]==int(fitted[mode,scope,str(i)][k]) for k in d)
                    rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
            for scope in ['first','all']:
                group=[r for r in rows if r['mode']==mode and r['scope']==scope]
                assert len(group)==3
                d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
                rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
                print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'],flush=True)
    if nested:
        assert len(memo['level_logs'])==60
        save(ROOT/'nested-levels-fit.csv',memo['level_logs'])
    save(ROOT/(prefix+'.csv'),rows)
    save(ROOT/(prefix+'-quality.csv'),diag if coarse else logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
