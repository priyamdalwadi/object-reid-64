from physical_transfer import (np,ROOT,save,threadpool_limits,read,subset,fit,masked,
                               gallery,result,panel,gates,development_ids,MASK)
from quarter_final import BASE,csv


def frames(group):
    return (4*group[:,None]+np.arange(4)).ravel()


def run():
    old=np.load(ROOT/'physical.npz')
    new=np.load(ROOT/'native-image.npz')
    assert np.array_equal(old['ids'],new['ids'])
    assert set(old['ids'].ravel())==set(development_ids())
    common=old['valid']&new['valid']
    prior={(int(r['panel']),int(r['shift'])):r for r in csv.DictReader((BASE/'physical-shifts.csv').open())
           if r['mode']=='local'}
    standard=read('turn-dev')
    changed=dict(standard,low=new['low'],sig=new['sig'])
    data=[]
    summary=[]
    for mode in ['standard','profile','neural','combined','rows']:
        source=changed if mode in ['neural','combined','rows'] else standard
        cache=new if mode in ['profile','combined','rows'] else old
        p,v,valid=cache['p'],cache['v'],cache['valid']
        for i in range(3):
            panels=np.arange(420).reshape(3,140)
            test,train,cal=[panels[(i+j)%3] for j in range(3)]
            refs=train[old['valid'].reshape(-1,4)[train].all(1)][:12]
            train=np.setdiff1d(train,refs)
            ref=subset(source,frames(refs))
            def part(group):
                return panel(ref,source,frames(group),p,v,valid,'combined' if mode=='rows' else 'shape')
            model=fit({'local':[part(train)]})
            t,h=gates([gallery(masked(model,part(cal)),0)[:2]],.5)
            s=masked(model,part(test))
            both=common[frames(test)].reshape(-1,4)
            for j in range(140):
                a,b,size,u=gallery(s,j)
                r=result([(a,b)],.5,t,h)
                orig=result([(a,b[2*np.arange(len(u))+u%2])],.5,t,h)
                if mode=='standard':
                    previous=prior[i,j]
                    assert all(r[k]==int(previous[k]) for k in r)
                g=(j+np.arange(22))%140
                known=(both[g,::2].all(1)[:,None]&both[g,1::2]).ravel()
                absent=both[u,1::2].ravel()
                z=np.vstack([a,b])
                left,right=np.sort(z,axis=1)[:,-2:].T
                ok=(right>left)&(right>=t)&(right+.5*(right-left)>=h)
                correct=ok[:44]&(a.argmax(1)==np.arange(44)//2)
                assert sum(correct)==r['correct'] and sum(ok[44:])==r['unknown']
                data.append(dict(mode=mode,panel=i,shift=j,t=t,h=h,size=size,**r,
                                 invalid_known=int(sum(a[np.arange(44),np.arange(44)//2]==MASK)),
                                 invalid_absent=int(sum((b==MASK).all(1))),
                                 common_correct=int(sum(correct&known)),common_known=int(sum(known)),
                                 common_unknown=int(sum(ok[44:]&absent)),common_absent=int(sum(absent)),
                                 original_unknown=orig['unknown'],original_false_pairs=orig['false_pairs']))
        for scope in ['first','all']:
            for group in [0,1,2,'pooled']:
                block=[r for r in data if r['mode']==mode and (scope=='all' or r['shift']==0)
                       and (group=='pooled' or r['panel']==group)]
                d=dict(mode=mode,scope=scope,panel=group,shifts=len(block),min_size=min(a['size'] for a in block),
                       max_size=max(a['size'] for a in block))
                for key in list(block[0])[6:]:
                    d[key]=sum(r[key] for r in block)
                summary.append(d)
                if group=='pooled':
                    print(mode,scope,[d[k] for k in ['correct','rank','unknown','false_pairs','common_correct','common_unknown','original_unknown']])
    save(ROOT/'native-summary.csv',summary)
    save(ROOT/'native-shifts.csv',data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
