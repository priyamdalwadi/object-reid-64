"""Isolated-pixel stress restricted to frame-relative shape measurements."""
from row_bounds import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                        audit,threadpool_limits,load_inputs,candidate_scores,
                        measurements,query_offsets,outcomes,generate,selector_for,
                        load,development_ids)
from cnn_frames import split
from turn_input import cv2
from physical_transfer import MASK


def variants(m):
    yield 'raw',m
    n,labels,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    areas=stats[:,cv2.CC_STAT_AREA].copy()
    areas[0]=0
    yield 'area8',areas[labels]>=8
    largest=np.zeros_like(m)
    if n>1:
        i=np.argmax(areas[labels]==areas.max())
        largest=labels==labels.flat[i]
    yield 'largest',largest
    kernel=np.ones((3,3),'u1')
    yield 'opening',cv2.morphologyEx(m,cv2.MORPH_OPEN,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    yield 'majority',cv2.filter2D(m,-1,kernel,borderType=cv2.BORDER_CONSTANT)>=5


def extrema(m):
    y=np.flatnonzero(m.any(1))
    return (y[[0,-1]]+.5)/144 if len(y) else np.zeros(2)


def prepare(old):
    ids=old['ids'].ravel()
    assert set(ids)==set(development_ids())
    _,masks=load(ids)
    native=np.load(ROOT/'native-image.npz')
    assert np.array_equal(old['ids'],native['ids'])
    valid=native['valid']
    side=valid&(np.arange(len(valid))%2==1)
    injected=np.zeros_like(side)
    banks={key:np.zeros((2,len(valid),2)) for key,_ in variants(np.zeros((144,192),'u1'))}
    fallback={key:np.zeros((2,len(valid)),bool) for key in banks}
    for j,m in enumerate(masks.reshape(-1,144,192)):
        noisy=m.copy()
        if side[j] and not m[:2].any():
            noisy[0,96]=1
            injected[j]=True
        for arm,mask in enumerate([m,noisy]):
            for key,cleaned in variants(mask):
                fallback[key][arm,j]=valid[j] and not cleaned.any()
                banks[key][arm,j]=extrema(cleaned if cleaned.any() else mask)
    clean=banks['raw'][0]
    logs=[]
    for key,(v,w) in banks.items():
        assert np.array_equal(v[~injected],w[~injected])
        delta=144*abs(v-w)
        changed=(delta>0).any(1)
        if key=='raw':
            assert np.array_equal(changed,injected)
        logs.append(dict(method=key,valid=valid.sum(),valid_probes=side.sum(),injected=injected.sum(),
                         fallback=fallback[key][0].sum(),stress_fallback=fallback[key][1,side].sum(),
                         clean_change=((v!=clean).any(1)&valid).sum(),stress_change=changed.sum(),
                         byte_change=(np.rint(255*v)!=np.rint(255*w)).any(1).sum(),
                         mean_top_pixels=delta[injected,0].mean(),max_top_pixels=delta[:,0].max()))
    return banks,logs


def run():
    old=np.load(ROOT/'physical.npz')
    banks,logs=prepare(old)
    tables=dict(generate(old,None,{'setup32'}))['setup32']
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'row-bounds.csv').open())}
    rows=[]
    memo={}
    for neural,selector in [('2026-gaussian',None),('eig-16',selector_for('eig',16,[],{}))]:
        control={}
        for key,(bounds,noisy) in banks.items():
            source=load_inputs(True,True,selector,palettes=tables,palette_metric='twins-enum-mean',
                               local_detail=np.zeros((1680,4)),dual=('original',0,None,memo),
                               row_bounds=(bounds,True))
            for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
                def corrected(pack,values):
                    q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
                    off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
                    raw,ok=candidate_scores(pack,values,pack,values[1::2],model,scale,True)
                    s=adjust(raw,.25*off['maximum'])
                    return np.where(ok,s-.25*q[:,None],MASK),raw
                (cp,cv),(ep,values)=packs
                c,raw=corrected(cp,cv)
                assert np.array_equal(raw,masked(model,ca))
                cal=[gallery(c,0)[:2]]
                t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
                h=gates(cal,.5)[1]
                test=split(old,i)[0]
                ix=(4*test[:,None]+[1,3]).ravel()
                assert np.array_equal(ep[3][:,:2],bounds[ix])
                v=ep[3].copy()
                v[:,:2]=noisy[ix]
                perturbed=(*ep[:3],v,*ep[4:])
                for state,pack in [('clean',ep),('stress',perturbed)]:
                    e,raw=corrected(pack,values)
                    if state=='clean':
                        assert np.array_equal(raw,masked(model,ev))
                        original=e
                    elif np.array_equal(v,ep[3]):
                        assert np.array_equal(original,e)
                    block=trials(e,140)
                    hit,err,_=outcomes(block,t,h)
                    if state=='clean':
                        if key=='raw':
                            control[i]=hit,err
                        ref,base=control[i]
                        clean=hit,err
                    else:
                        ref,base=clean
                    for scope,n in [('first',1),('all',140)]:
                        d=audit(block[:n],'sum',t,h)
                        if key=='raw' and state=='clean':
                            assert all(d[k]==int(prior[neural+'-p0-extra1',scope,str(i)][k]) for k in d)
                        d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                                 added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
                        rows.append(dict(neural=neural,method=key,state=state,scope=scope,panel=i,t=t,h=h,**d))
            print(neural,key,flush=True)
    assert len(rows)==120
    save(ROOT/'clean-bounds.csv',rows)
    save(ROOT/'clean-bounds-quality.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
