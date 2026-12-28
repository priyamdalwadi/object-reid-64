"""Physical native float and fixed-size sign comparison."""
from angle_fit import (np,ROOT,BASE,save,csv,development_ids,threadpool_limits,
                       build,compare_panel,frames,subset,train,masked,gates,
                       gallery,trials,audit)
from nuisance import transform
from record64 import normalize


def fields(ref,source,idx,cache):
    pack=build(ref,source,idx,cache)
    m,q,_,_,_,base=pack
    x,valid=compare_panel(pack,{},-1,False)
    a,_=transform(ref,subset(source,idx),4,.5)
    good=base.any(1)
    photo=np.concatenate([base[:,32:48].reshape(-1,4,4),base[:,48:56].reshape(-1,4,2)],2)
    aux=np.hstack([photo[:,[0,3]].reshape(-1,12),base[:,56:]])
    matrices=[]
    for key in ['low','sig']:
        mu=ref[key][::2].mean(0)
        u=normalize(a[key][::2]-mu).reshape(len(base),2,-1).mean(1)
        e=normalize((u+mu)-mu)
        probe=normalize(q[key]-m[key+'_mean'])
        p=m[key+'_proj']
        ortho,r=np.linalg.qr(p.astype(float),mode='reduced')
        ortho=(ortho*np.sign(np.diag(r))).astype('f')
        matrices.append((e,probe,p,ortho))
    return x,valid,base,aux,good,matrices


def compare(data,mode):
    x,valid,base,aux,good,matrices=data
    widths=(224,128) if mode.endswith('wide') else (160,96)
    parts=[]
    probes=[]
    for (e,q,p,ortho),w in zip(matrices,widths):
        if mode=='float':
            parts.append(e.astype('<f4').view('u1'))
            probes.append(q)
        else:
            proj=(ortho if mode.startswith('qr') else p)[:,:w]
            parts.append(np.packbits(e@proj>=0,axis=1))
            probes.append(normalize(q@proj))
    neural=np.hstack(parts)
    if mode=='full':
        assert np.array_equal(neural[good],base[good,:32])
    pad=max(0,44-neural.shape[1])
    record=np.hstack([neural,np.zeros((len(base),pad),'u1'),aux])
    record[~good]=0
    blob=record.tobytes()
    size=20+sum(v.shape[1]*4 for v in probes) if mode=='float' else 64
    assert len(blob)==size*len(base)
    decoded=np.frombuffer(blob,'u1').reshape(len(base),size)
    assert np.array_equal(decoded[:,-20:],aux) and not decoded[~good].any()
    out=x.copy()
    start=0
    for j,(part,q) in enumerate(zip(parts,probes)):
        block=decoded[:,start:start+part.shape[1]].copy()
        start+=part.shape[1]
        if mode=='float':
            sim=q.astype(float)@block.view('<f4').astype(float).T
        else:
            sign=np.unpackbits(block,axis=1).astype(float)*2-1
            sim=q.astype(float)@sign.T/np.sqrt(sign.shape[1])
        cos=(np.where(good,decoded[:,-8+j],128).astype(float)-128)/127
        out[:,:,j]=(sim/np.sqrt((1+cos)/2).clip(.5)).clip(-1,1)
    if mode=='full':
        assert np.array_equal(out[valid],x[valid])
    return out,valid,size


def main(custom=None,output='physical-bits.csv'):
    cache=dict(np.load(ROOT/'native-image.npz'))
    old=np.load(ROOT/'physical.npz')
    ids=cache['ids']
    assert set(ids.ravel())==set(development_ids()) and np.array_equal(old['ids'],ids)


    source=dict(low=cache['low'],sig=cache['sig'],lab=cache['p'][:,:,:4].reshape(-1,16))
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'angle-fit.csv').open())
           if r['mode']=='full'}

    modes=list(custom) if custom else ['full','wide','qr','qrwide','float']
    rows=[]
    for i in range(3):
        test,learn,cal=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
        refs=learn[old['valid'].reshape(-1,4)[learn].all(1)][:12]
        learn=np.setdiff1d(learn,refs)
        ref=subset(source,frames(refs))
        bank=[fields(ref,source,frames(g),cache) for g in [learn,cal,test]]
        for mode in modes:
            parts=[compare(data,'full' if custom else mode) for data in bank]
            tr,ca,ev=[v[:2] for v in parts]
            size=parts[0][2]
            if custom and mode!='full':
                score=custom[mode](tr)
            else:
                model=train([tr])
                score=lambda data: masked(model,data)
            t,h=gates([gallery(score(ca),0)[:2]],.5)
            block=trials(score(ev),140)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if mode=='full':
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                assert d['invalid']==int(prior[scope,str(i)]['invalid'])
                rows.append(dict(mode=mode,scope=scope,panel=i,record_bytes=size,t=t,h=h,**d))
    for mode in modes:
        for scope in ['first','all']:
            group=[r for r in rows if r['scope']==scope and r['mode']==mode]
            assert len(group)==3
            pooled={key:sum(r[key] for r in group) for key in d}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',record_bytes=group[0]['record_bytes'],t='',h='',**pooled))
            print(mode,scope,pooled['correct'],pooled['rank'],pooled['unknown'],pooled['false_pairs'])
    save(ROOT/output,rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
