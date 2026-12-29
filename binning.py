"""Joint color allocation with role-isolated palette learning."""
from palette import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,split,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,frames,
                     measurements,query_offsets,outcomes,KMeans,cdist,pixels)


def generate(old,logs,include=None,splitter=split,widths=(24,16,32,48),observe=None,pixel_data=None):
    data=pixels(old) if pixel_data is None else pixel_data
    keys=[p[:,1].astype(int)*256+p[:,2] for p in data]
    grid=np.arange(65536)
    colors=np.column_stack([np.zeros(len(grid)),grid//256,grid%256])
    for expanded in (False,True):
        for bins in widths:
            mode=('expanded' if expanded else 'setup')+str(bins)
            if include is not None and mode not in include:
                continue
            tables={}
            for i in range(3):
                test,learn,cal,refs=splitter(old,i)
                for fold,held in enumerate([*np.split(learn,4),None]):
                    if not expanded and held is not None:
                        continue
                    others=learn if held is None else np.setdiff1d(learn,held)
                    assert not np.intersect1d(np.r_[refs,others],np.r_[test,cal]).size
                    if held is not None:
                        assert not np.intersect1d(others,held).size
                    rng=np.random.default_rng(2026)
                    def draw(j,n):
                        return keys[j][rng.choice(len(keys[j]),n,replace=len(keys[j])<n)]
                    sample=[draw(j,256) for j in frames(refs)]
                    skipped=0
                    if expanded:
                        for j in frames(others):
                            if len(keys[j]):
                                sample.append(draw(j,32))
                            else:
                                skipped+=1
                    x=colors[np.concatenate(sample)]
                    centers=KMeans(bins,random_state=2026,n_init=10,algorithm='lloyd').fit(x).cluster_centers_
                    # Temporary lookup only, equivalent to classifying each pixel separately.
                    lookup=cdist(colors,centers,'sqeuclidean').argmin(1)
                    if observe is not None:
                        observe(i,held,lookup,keys)
                    ix=np.arange(len(data)) if held is None else frames(held)
                    hist=np.stack([np.bincount(lookup[keys[j]],minlength=bins)/max(1,len(keys[j])) for j in ix])
                    assert np.allclose(hist.sum(1),[len(keys[j])>0 for j in ix])
                    if held is None:
                        tables[i]=hist
                        target=hist[frames(test)]
                    else:
                        tables[i,tuple(held)]=target=hist
                    if logs is None:
                        continue
                    e=target[::2].reshape(-1,2,bins)
                    ok=e.any(2).all(1)
                    digits=np.rint(((1<<(96//bins))-1)*np.sqrt(e[ok].mean(1)))
                    logs.append(dict(mode=mode,panel=i,fold=fold,samples=len(x),skipped=skipped,
                                     valid=ok.sum(),empty=(~digits.any(1)).sum(),occupied=(digits>0).sum(),
                                     total=digits.size,centroid_bytes=centers.nbytes))
                if not expanded:
                    for held in np.split(learn,4):
                        tables[i,tuple(held)]=tables[i][frames(held)]
            yield mode,tables


def run():
    rows=[]

    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'palette.csv').open())
           if r['mode']=='L0-s0'}
    logs=[]
    for mode,hist in generate(np.load(ROOT/'physical.npz'),logs):
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in load_inputs(True,True,palettes=hist):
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
            hit=outcomes(block,t,h)[0]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='setup24':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'],flush=True)
    save(ROOT/'binning.csv',rows)
    save(ROOT/'binning-fit.csv',logs)



if __name__=='__main__':
    with threadpool_limits(1):
        run()
