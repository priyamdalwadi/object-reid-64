"""Joint foreground color distributions in the 12-byte auxiliary field."""
from candidate import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,split,
                       ties,audit,threadpool_limits,load_inputs,candidate_scores,frames)
from quarter_final import measurements
from two_way import query_offsets
from failure import outcomes
from turn_input import load,development_ids,cv2
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist


def pixels(old):
    ids=old['ids'].ravel()
    assert set(ids)==set(development_ids())
    images,masks=load(ids)
    result=[]
    for im,m in zip(images.reshape(-1,144,192,3),masks.reshape(-1,144,192)):
        keep=cv2.erode(m,np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        lab=cv2.cvtColor(im,cv2.COLOR_BGR2Lab)[keep]
        result.append(lab if len(lab)>=8 else lab[:0])
    native=np.load(ROOT/'native-image.npz')
    assert np.array_equal(native['ids'],old['ids'])
    assert np.array_equal(native['valid'],np.array([len(p)>0 for p in result]))
    return result


def generate(old,logs):
    yield 'control',None
    data=pixels(old)
    for light in (0,.5):
        modes={s:[] for s in [0,6,12]}
        for i in range(3):
            test,_,_,refs=split(old,i)
            rng=np.random.default_rng(2026)
            weights=np.array([light,1.,1.])
            sample=np.vstack([data[j][rng.choice(len(data[j]),256,replace=len(data[j])<256)]
                              for j in frames(refs)])*weights
            assert sample.shape==(12288,3)
            centers=KMeans(24,random_state=2026,n_init=10,algorithm='lloyd').fit(sample).cluster_centers_
            hist={s:np.zeros((len(data),24)) for s in modes}
            for j,p in enumerate(data):
                if not len(p):
                    continue
                d=cdist(p*weights,centers,'sqeuclidean')
                hist[0][j]=np.bincount(d.argmin(1),minlength=24)/len(p)
                d-=d.min(1,keepdims=True)
                for s in (6,12):
                    a=np.exp(d/(-2*s*s))
                    hist[s][j]=(a/a.sum(1,keepdims=True)).mean(0)
            for s,h in hist.items():
                assert np.allclose(h.sum(1),[bool(len(p)) for p in data])
                modes[s].append(h)
                e=h[frames(test)[::2]].reshape(-1,2,24)
                ok=e.any(2).all(1)
                digits=np.rint(15*np.sqrt(e[ok].mean(1)))
                assert (digits.max(1)>0).all() and digits.max()<=15
                logs.append(dict(panel=i,light=light,sigma=s,records=ok.sum(),
                                 occupied=(digits>0).sum(),saturated=(digits==15).sum(),
                                 bins=digits.size,centroid_bytes=centers.nbytes))
            print('palette',light,i,flush=True)
        for s,h in modes.items():
            yield f'L{light}-s{s}',h


def run():
    rows=[]

    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'two-way-gates.csv').open())
           if r['limit']=='24' and r['beta']=='0.5'}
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
                if mode=='control':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                d.update(ties=ties(block[:n]),large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'],flush=True)
    save(ROOT/'palette.csv',rows)
    save(ROOT/'palette-fit.csv',logs)



if __name__=='__main__':
    with threadpool_limits(1):
        run()
