"""Joint distributions of foreground height and chroma at fixed record size."""
from pyramid import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate,selector_for)
from palette import load,cv2,split,frames
from twin_codec import encode,decode
from turn_limit import optimum


def colors(old,logs):
    labels={}
    def observe(i,held,lookup,keys):
        assert held is None
        labels[i]=[lookup[k] for k in keys]
    origin=dict(generate(old,None,{'setup32'},observe=observe))['setup32']
    _,masks=load(old['ids'].ravel())
    heights=[]
    for m in masks.reshape(-1,144,192):
        y=np.nonzero(cv2.erode(m,np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0))[0]
        _,top,_,h=cv2.boundingRect(m)
        heights.append((y+.5-top)/h if len(y)>=8 else np.empty(0))
    yield 'original',origin
    for mode in ('uniform','linear','hard'):
        tables={}
        for i in range(3):
            values=[]
            for k,y in zip(labels[i],heights):
                assert len(k)==len(y) and ((y>0)&(y<1)).all()
                b={'uniform':np.full_like(y,.5),'linear':y,'hard':(y>=.5).astype(float)}[mode]
                row=np.concatenate([np.bincount(k,weights=w,minlength=32) for w in [1-b,b]])
                values.append(row/max(1,len(k)))
            v=tables[i]=np.stack(values)
            assert np.allclose(v[:,:32]+v[:,32:],origin[i])
            test,learn,_,_=split(old,i)
            for held in np.split(learn,4):
                tables[i,tuple(held)]=v[frames(held)]
            e=v[frames(test)[::2]].reshape(-1,2,64)
            good=e[e.any(2).all(1)]
            code,d=encode(good,'pooled')
            assert code.shape==(len(good),16) and code.dtype==np.uint8
            assert np.array_equal(decode(code,64,'pooled'),d)
            assert np.array_equal(code,encode(good[:,::-1],'pooled')[0])
            occupied=good.mean(1)>0
            logs.append(dict(mode=mode,panel=i,valid=len(good),occupied=occupied.sum(),
                             lost=(occupied&(d[:,0]==0)).sum(),
                             empty_regions=(~good.reshape(-1,32).any(1)).sum()))
        yield mode,tables


def run():
    rows=[]
    limits=[]
    logs=[]
    memo={}
    bases={}
    old=np.load(ROOT/'physical.npz')
    banks=dict(colors(old,logs))
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'pyramid.csv').open())}
    for neural,selector in [('2026-gaussian',None),('eig-16',selector_for('eig',16,[],bases))]:
        reference={}
        for color,tables in banks.items():
            mode=neural+'-'+color
            metric='twins-enum-mean' if color=='original' else 'twins-pooled-mean'
            panels=[]
            source=load_inputs(True,True,selector,palettes=tables,
                               palette_metric=metric,local_detail=np.zeros((1680,4)),
                               dual=('original',0,None,memo))
            for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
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
                panels.append(block)
                hit,err,extra=outcomes(block,t,h)
                win=np.where(extra[2]>extra[3],extra[1][:,:,-1],-1)
                if color=='original':
                    reference[i]=hit,err,win
                old_hit,old_err,old_win=reference[i]
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    if color=='original':
                        assert all(d[k]==int(prior[neural,scope,str(i)][k]) for k in d)
                    d.update(known_flips=(win[:n,:44]!=old_win[:n,:44]).sum(),
                             unknown_flips=(win[:n,44:]!=old_win[:n,44:]).sum())
                    d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                    d.update(gain=(hit&~old_hit)[:n].sum(),loss=(~hit&old_hit)[:n].sum(),
                             added=(err&~old_err)[:n].sum(),removed=(~err&old_err)[:n].sum())
                    rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
            for scope in ['first','all']:
                group=[r for r in rows if r['mode']==mode and r['scope']==scope]
                assert len(group)==3
                d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
                rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
                print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'],flush=True)
                block=[v for panel in panels for v in panel[:1 if scope=='first' else 140]]
                hits,bad,pairs,t,h=optimum(block,'sum')
                check=audit(block,'sum',t,h)
                assert (hits,bad,pairs)==tuple(check[k] for k in ('correct','unknown','false_pairs'))
                limits.append(dict(mode=mode,scope=scope,**check))
    save(ROOT/'chroma-height.csv',rows)
    save(ROOT/'chroma-height-hindsight.csv',limits)
    save(ROOT/'chroma-height-coverage.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
