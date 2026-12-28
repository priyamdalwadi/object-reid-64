"""Describe within-query margins on previously observed errors."""
from collections import defaultdict
from binning import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,generate)
from turn_input import load,cv2
from physical_transfer import MASK

CHANNELS='dino sig height position shape brightness chroma laplacian gradient a b palette offset'.split()


def run():
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'role-shift.csv').open())
           if r['mode']=='original'}
    observed=defaultdict(dict)
    for r in csv.DictReader((BASE/'role-shift-pairs.csv').open()):
        key=tuple(int(r[k]) for k in ('panel','source','target'))
        observed[key][r['mode']]=[int(r[k]) for k in ('plus','minus')]
    pairs=sorted(k for k in observed if len(observed[k])==4)
    assert len(pairs)==28
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup24'}))['setup24']
    rows=[]
    detail=[]
    for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in load_inputs(True,True,palettes=tables,palette_metric='log'):
        scores=[]
        for data,(pack,values) in zip([ca,ev],packs):
            q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
            off=-.25*candidate_scores(pack,values,*cohorts['setup'],model,scale)[0]['maximum']
            s=adjust(masked(model,data),-off)
            scores.append(np.where(data[1],s-.25*q[:,None],s))
        c,e=scores
        cal=[gallery(c,0)[:2]]
        t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
        h=gates(cal,.5)[1]
        block=trials(e,140)
        for scope,n in [('first',1),('all',140)]:
            d=audit(block[:n],'sum',t,h)
            assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
        def compare(kind,a,choices):
            mate=a//2
            v=np.where(choices==mate[:,None],MASK,e[a[:,None],choices])
            best=v.max(1)
            ok=(e[a,mate]>MASK)&(best>MASK)
            b=choices[np.arange(len(a)),v.argmax(1)]
            ties=((v==best[:,None]).sum(1)>1)&ok
            a,b,mate=a[ok],b[ok],mate[ok]
            delta=e[a,mate]-e[a,b]
            terms=np.column_stack([(ev[0][a,mate]-ev[0][a,b])*model[0],off[mate]-off[b]])
            assert np.allclose(delta,terms.sum(1),atol=1e-9,rtol=0)
            rows.append(dict(panel=i,kind=kind,total=len(ok),valid=len(a),ties=ties.sum(),
                             higher=(delta>0).sum(),equal=(delta==0).sum(),margin=delta.mean(),
                             **dict(zip(CHANNELS,terms.mean(0)))))
            if kind=='recurring':
                for j,(u,w) in enumerate(zip(a,b)):
                    detail.append(dict(panel=i,source=u//2,target=w,angle=90+180*(u%2),
                                       errors=observed[i,u//2,w]['original'][u%2],
                                       margin=delta[j],**dict(zip(CHANNELS,terms[j]))))
        p=[(a,b) for k,a,b in pairs if k==i]
        compare('recurring',np.array([2*a+s for a,b in p for s in (0,1)]),
                np.array([[b] for a,b in p for _ in (0,1)]))
        compare('full',np.arange(280),np.tile(np.arange(140),(280,1)))
        galleries=(np.arange(140)[:,None]+np.arange(22))%140
        compare('rolling',(2*galleries[:,:,None]+[0,1]).ravel(),np.repeat(galleries,44,0))
    save(ROOT/'recurring.csv',rows)
    save(ROOT/'recurring-details.csv',detail)
    ids=old['ids']
    wanted=sorted({int(ids[i,j]) for i,a,b in pairs for j in [a,b]})
    images,masks=load(wanted)
    for i in range(3):
        lines=[]
        for k,a,b in pairs:
            if i!=k:
                continue
            line=[]
            for j in [a,b]:
                idx=wanted.index(int(ids[i,j]))
                for angle in [0,2,1,3]:
                    frame=images[idx,angle].copy()
                    contours,_=cv2.findContours(masks[idx,angle],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(frame,contours,-1,(0,100,0),1)
                    cv2.putText(frame,str(j),(2,15),0,.45,(255,255,255))
                    line.append(cv2.resize(frame,(128,96),interpolation=cv2.INTER_AREA))
                line.append(np.full((96,6,3),255,'u1'))
            lines.append(np.hstack(line))
        assert cv2.imwrite(str(ROOT/f'recurring-{i}.png'),np.vstack(lines))


if __name__=='__main__':
    with threadpool_limits(1):
        run()
