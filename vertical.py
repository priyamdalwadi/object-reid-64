"""Vertical silhouette summaries using the twelve empty bytes of short."""
from angle_fit import (np,ROOT,BASE,save,csv,development_ids,threadpool_limits,
                       build,compare_panel,frames,subset,train,masked,gates,
                       gallery,trials,audit)
from turn_input import load


def profile(mask):
    y=np.nonzero(mask)[0]
    if not len(y):
        return np.zeros(36)
    counts=mask.sum(1)[y.min():y.max()+1]
    row=(np.arange(len(counts))+.5)/len(counts)
    values=[]
    for k in [12,6]:
        values.append(np.quantile((y+.5)/144,(np.arange(k)+.5)/k))
        bins=(row*k).astype(int)
        values.append(np.bincount(bins,weights=counts/counts.max(),minlength=k)/
                      np.bincount(bins,minlength=k).clip(1))
    return np.concatenate(values)


def augment(pack,values,groups):
    if not groups:
        return compare_panel(pack,{},-1,False)
    vals=np.hstack([values[:,a:b] for a,b in groups])
    assert vals.min()>=0 and vals.max()<=1
    e=vals[::2].reshape(-1,2,vals.shape[1]).mean(1)
    code=np.zeros((len(e),12),'u1')
    code[:,:e.shape[1]]=np.rint(e*255)
    q=np.rint(vals[1::2]*255)
    (x,ok),decoded=compare_panel(pack,{},-1,False,code)
    assert np.array_equal(decoded[ok.any(0)],code[ok.any(0)])
    terms=[x]
    j=0
    for a,b in groups:
        sl=slice(j,j+b-a)
        delta=abs(q[:,None,sl]-decoded[None,:,sl])
        terms.extend([np.log1p(delta.mean(2)),np.log1p(delta.max(2))])
        j+=b-a
    return np.dstack(terms),ok


def main():
    cache=dict(np.load(ROOT/'native-image.npz'))
    old=np.load(ROOT/'physical.npz')
    ids=cache['ids']
    assert set(ids.ravel())==set(development_ids()) and np.array_equal(old['ids'],ids)
    _,masks=load(ids.ravel())
    values=np.stack([profile(v) for v in masks.reshape(-1,144,192)])
    source=dict(low=cache['low'],sig=cache['sig'],lab=cache['p'][:,:,:4].reshape(-1,16))
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'angle-fit.csv').open())
           if r['mode']=='full'}
    modes=dict(full=[],Y12=[(0,12)],W12=[(12,24)],Y6=[(24,30)],W6=[(30,36)],mixed=[(24,30),(30,36)])
    rows=[]
    for i in range(3):
        test,learn,cal=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
        refs=learn[old['valid'].reshape(-1,4)[learn].all(1)][:12]
        learn=np.setdiff1d(learn,refs)
        ref=subset(source,frames(refs))
        bank=[(build(ref,source,frames(g),cache),values[frames(g)]) for g in [learn,cal,test]]
        for mode,groups in modes.items():
            tr,ca,ev=[augment(pack,v,groups) for pack,v in bank]
            model=train([tr])
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            block=trials(masked(model,ev),140)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='full':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
    for mode in modes:
        for scope in ['first','all']:
            group=[r for r in rows if r['scope']==scope and r['mode']==mode]
            assert len(group)==3
            pooled={key:sum(r[key] for r in group) for key in d}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**pooled))
            print(mode,scope,pooled['correct'],pooled['rank'],pooled['unknown'],pooled['false_pairs'])
    save(ROOT/'vertical.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
