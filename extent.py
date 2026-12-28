"""Pack shape and log extent into the four existing silhouette bytes."""
from sklearn.preprocessing import StandardScaler
from turn_cnn import (np,ROOT,BASE,save,csv,threadpool_limits,build,frames,subset,train,
                       masked,gates,gallery,trials,audit,moments,centered,encode,estimate,
                       samples,optimize,ARMS,ties,split,development_ids)
from robust import scales,remap,balanced
from turn_input import load
from failure import outcomes

LIMIT=np.log([192,144*192])


def compact(pack,v,extent,n):
    r=pack[-1].copy()
    good=r.any(1)
    # The short photometric block and the sign block are identical to encode.
    photo=np.concatenate([r[:,32:48].reshape(-1,4,4),r[:,48:56].reshape(-1,4,2)],2)
    r[:,32:44]=photo[:,[0,3]].reshape(-1,12)
    r[:,44:56]=np.packbits(v[::2].reshape(-1,2,96).mean(1)>=0,axis=1)
    digits=np.rint(r[:,60:]/17.).astype('u1')
    r[:,60:62]=(digits[:,::2]<<4)|digits[:,1::2]
    r[:,62:]=0
    if n:
        e=extent[::2].reshape(-1,2,2).mean(1)
        code=1+np.rint(254*e/LIMIT)
        assert code.min()>=1 and code.max()<=255
        r[:,-n:]=code[:,-n:]
    r[~good]=0
    blob=r.tobytes()
    assert len(blob)==64*len(r)
    rec=np.frombuffer(blob,'u1').reshape(-1,64)
    z=rec[:,60:62]
    unpacked=np.stack([z>>4,z&15],2).reshape(-1,4)
    assert np.array_equal(unpacked,digits)
    # Expand only decoded fields for the existing comparison routine.
    scratch=rec.copy()
    scratch[:,60:]=unpacked*17
    p=rec[:,32:44].reshape(-1,2,6)
    scratch[:,32:56]=0
    scratch[:,32:48].reshape(-1,4,4)[:,[0,3]]=p[:,:,:4]
    scratch[:,48:56].reshape(-1,4,2)[:,[0,3]]=p[:,:,4:]
    from stripes import compare_panel
    (x,ok),bits=compare_panel((*pack[:-1],scratch),{},-1,False,rec[:,44:56])
    sim=v[1::2].astype(float)@(np.unpackbits(bits,axis=1)*2.-1).T/np.sqrt(96)
    if n:
        est=(rec[:,-n:].astype(float)-1)*LIMIT[-n:]/254
        delta=abs(extent[1::2,None,-n:]-est[None])
        x=np.dstack([x,sim,delta])
    else:
        x=np.dstack([x,sim])
    return x,ok


def mapped(parts,interact):
    scale=scales(parts[:4]).clip(1)
    data=[remap(part,'log',scale) for part in parts]
    if not interact:
        return data
    x,y,w=map(np.concatenate,zip(*(balanced(d,None) for d in data[:4])))
    std=StandardScaler().fit(x,sample_weight=w)
    out=[]
    for x,ok in data:
        z=(x-std.mean_)/std.scale_
        out.append((np.dstack([x,z[:,:,:12]*z[:,:,12:].mean(2,keepdims=True)]),ok))
    return out


def run():
    old=np.load(ROOT/'physical.npz')
    ids=old['ids'].ravel()
    cache=dict(np.load(ROOT/'native-image.npz'))
    tok=dict(np.load(ROOT/'words-12.npz'))
    assert set(ids)==set(development_ids())
    assert all(np.array_equal(c['ids'].ravel(),ids) for c in [cache,tok])
    pools=moments(tok)['mean']
    _,masks=load(ids)
    extent=np.log(np.stack([masks.any(2).sum(2),masks.sum((2,3))],2).reshape(-1,2).clip(1))
    source=dict(low=cache['low'],sig=cache['sig'],lab=cache['p'][:,:,:4].reshape(-1,16))
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'robust.csv').open()) if r['mode']=='log'}
    rows=[]
    for i in range(3):
        test,learn,cal,refs=split(old,i)
        ref=subset(source,frames(refs))
        values=centered(pools,frames(refs),tok['count'])
        bank={k:[] for k in ['original','packed','area','both']}
        for j,held in enumerate([*np.split(learn,4),None]):
            other=learn if held is None else np.setdiff1d(learn,held)
            maps=estimate(ref,[(source,cache)],other,i,j,[])['discriminant']
            for g in ([held] if held is not None else [cal,test]):
                ix=frames(g)
                pack=build(ref,source,ix,cache,maps)
                anchor=encode(pack,values[ix])[0]
                bank['original'].append(anchor)
                for n,key in enumerate(['packed','area','both']):
                    part=compact(pack,values[ix],extent[ix],n)
                    assert np.array_equal(part[1],anchor[1])
                    assert np.array_equal(part[0][:,:,[0,1,2,3,*range(5,12)]],anchor[0][:,:,[0,1,2,3,*range(5,12)]])
                    bank[key].append(part)
        width=extent[frames(test),0].reshape(-1,4)
        large=abs(width[:,1::2]-width[:,::2].mean(1,keepdims=True))>=np.log(2)
        eligible=bank['original'][-1][1][np.arange(280),np.arange(280)//2].reshape(140,2)
        large&=eligible
        flags=large[(np.arange(140)[:,None]+np.arange(22))%140].reshape(140,44)
        for mode in ['original','packed','area','both','area_int','both_int']:
            *fit,ca,ev=mapped(bank[mode.split('_')[0]],mode.endswith('_int'))
            base=train(fit)
            model=optimize(samples(fit,base[2]),base,ARMS['neg5'],{})
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            block=trials(masked(model,ev),140)
            hit=outcomes(block,t,h)[0]
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                d['ties']=ties(block[:n])
                if mode=='original':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                d.update(large=flags[:n].sum(),large_hits=(hit&flags)[:n].sum())
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        print('done',i,flush=True)
    for mode in dict.fromkeys(r['mode'] for r in rows):
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['large_hits'],d['large'])
    save(ROOT/'extent.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
