"""Compare local end-band summaries at a fixed four bytes."""
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     ties,audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,outcomes,generate)
from turn_input import load,cv2


def variants(old,logs):
    yield 'outline',None
    yield 'empty',np.zeros((1680,4))
    images,masks=load(old['ids'].ravel())
    valid=np.load(ROOT/'native-image.npz')['valid']
    values=np.zeros((1680,4,6))
    sparse=np.zeros((1680,4),bool)
    for j,(im,m) in enumerate(zip(images.reshape(-1,144,192,3),masks.reshape(-1,144,192))):
        y,x=np.nonzero(cv2.erode(m,np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0))
        assert valid[j]==(len(y)>=8)
        if not valid[j]:
            continue
        _,top,_,h=cv2.boundingRect(m)
        band=np.searchsorted([.15,.5,.85],(y+.5-top)/h,side='right')
        l,a,b=cv2.cvtColor(im,cv2.COLOR_BGR2Lab)[y,x].astype(float).T
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
        dx=cv2.Sobel(gray,-1,1,0)[y,x]
        dy=cv2.Sobel(gray,-1,0,1)[y,x]
        data=np.column_stack([l,2*np.hypot(a-128,b-128),48*np.log1p(np.hypot(dx,dy)/4),
                              48*np.log1p(abs(dy)/4),a,b])
        for k in range(4):
            sparse[j,k]=(band==k).sum()<8
            values[j,k]=(data if sparse[j,k] else data[band==k]).mean(0)
    for k,mode in enumerate(['light','chroma','gradient','vertical','ab','light_grad']):
        if k<4:
            v=values[:,:,k]
            fallback=sparse
        else:
            v=values[:,[0,3]][:,:,[4,5] if k==4 else [0,2]].reshape(-1,4)
            fallback=sparse[:,[0,3]]
        for i,idx in enumerate(np.split(np.arange(1680),3)):
            ix=idx[valid[idx]]
            logs.append(dict(mode=mode,panel=i,views=len(ix),bands=fallback[ix].size,
                             sparse=fallback[ix].sum(),values=v[ix].size,clipped=(v[ix]>255).sum(),
                             saturated=(v[ix]>=255).sum()))
        yield mode,v.clip(0,255)/255


def run():
    rows=[]
    logs=[]
    reference={}
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'kernels.csv').open())
           if r['mode']=='setup24-log'}
    recurring=np.zeros((3,140,140),bool)
    for r in csv.DictReader((BASE/'recurring-details.csv').open()):
        recurring[int(r['panel']),int(r['source']),int(r['target'])]=True
    assert recurring.sum()==28
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup24'}))['setup24']
    for mode,detail in variants(old,logs):
        source=load_inputs(True,True,palettes=tables,palette_metric='log',local_detail=detail)
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
            if mode=='empty':
                assert scale[2]==1 and model[0][4]==0
                assert all(not part[0][:,:,4].any() for part in [ca,ev])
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
            hit,err,extra=outcomes(block,t,h)
            if mode=='outline':
                reference[i]=hit,err
            old_hit,old_err=reference[i]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='outline':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                shift,idx=np.nonzero(err[:n])
                a=(shift+22+idx//2)%140
                b=(shift+extra[1][shift,44+idx,-1])%140
                d['recurring']=recurring[i,a,b].sum()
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
    save(ROOT/'rim.csv',rows)
    save(ROOT/'rim-coverage.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
