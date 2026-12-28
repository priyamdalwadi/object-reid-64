from reconstruct import (setup,np,BASE,ROOT,NEW,read,folds,gates,result,save,
                         threadpool_limits,csv,features,normalize)
from quarter_final import measurements

WIDTH={'fused':64,'quant':16,'dino':32,'sig':16,'neural':48,'dino384':48,
       'sig384':48,'neural512':64,'fused_shift':64,'quant_shift':16}


def expanded(k,a,m,refs,q,width):
    p=m[k+'_proj']
    extra=np.random.default_rng(2027).normal(size=(768,width-p.shape[1])).astype('f')
    proj=np.hstack([p,extra])
    x=normalize(normalize(a[k][::2]-refs[k][::2].mean(0)).reshape(22,2,-1).mean(1))
    z=np.packbits(x@proj>=0,axis=1)
    b=normalize(normalize(q[k]-m[k+'_mean'])@proj).astype(float)
    return z,b


def inputs():
    d={k:{} for k in WIDTH}
    profiles=read('distribution')
    support=np.load(ROOT/'reference-quantiles.npy').astype(float)
    for i,c,refs,a,m,q,rec,base in setup():
        orig=np.frombuffer(rec,'u1').reshape(22,64)
        z=profiles['arr_'+str(i)]
        probe=np.vstack([z[1:88:2],z[88:]]).astype(float)
        r=support[i].reshape(12,4,16)
        shift=np.median(r[:,::2].mean(1)-r[:,1::2].mean(1),axis=0)
        for name in d:
            packed=np.zeros_like(orig)
            if name in ['dino384','sig384','neural512']:
                widths={'dino384':(384,0),'sig384':(0,384),'neural512':(320,192)}[name]
                x=np.zeros_like(base)
                cursor=0
                for j,(k,w) in enumerate(zip(['low','sig'],widths)):
                    if not w:
                        continue
                    code,b=expanded(k,a,m,refs,q,w)
                    ix=slice(cursor,cursor+w//8)
                    packed[:,ix]=code
                    bits=np.unpackbits(packed[:,ix],axis=1).astype(float)*2-1
                    x[:,:,j]=b@bits.T/np.sqrt(w)
                    cursor+=w//8
                assert cursor==WIDTH[name]
            else:
                if name.startswith('fused') or name in ['dino','neural']:
                    packed[:,:32]=orig[:,:32]
                if name.startswith('fused') or name in ['sig','neural']:
                    packed[:,32:48]=orig[:,32:48]
                if name.startswith(('fused','quant')):
                    packed[:,48:]=orig[:,48:]
                v=np.clip(probe+shift,1,255) if name.endswith('_shift') else probe
                x=features(m,packed.tobytes(),q,v,'quantile')[:,:,:6]
                if name.startswith('quant') or name=='sig':
                    x[:,:,0]=0
                if name.startswith('quant') or name=='dino':
                    x[:,:,1]=0
                if name=='fused':
                    np.testing.assert_array_equal(x,base)
            assert packed.nbytes==1408
            d[name].setdefault(c,[]).append(x)
    return d


def run():
    rows=[]
    controls={}
    prior={(r['category'],float(r['h'])):r for r in csv.DictReader((BASE/'roles.csv').open())
           if r['mode']=='role'}
    for name,data in inputs().items():
        splits=list(folds(data))
        for h in [0,.5]:
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in splits:
                t,g=gates(inner,h)
                r=result(ev,h,t,g)
                if name=='fused':
                    assert all(int(prior[c,h][k])==r[k] for k in r)
                (a,b,_,correct),_,_=measurements(ev)
                ok=correct&(a>=t)&(a+h*b>=g)
                controls[name,h,c]=ok
                match='quant' if name=='quant_shift' else 'fused'
                reference=controls[match,h,c]
                r.update(rescued=int(sum(ok&~reference)),lost=int(sum(~ok&reference)))
                rows.append(dict(mode=name,bytes_used=WIDTH[name],h=h,category=c,t=t,g=g,**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for label,parts in pools.items():
                agg={k:sum(a[k] for a in parts) for k in r}
                rows.append(dict(mode=name,bytes_used=WIDTH[name],h=h,category=label,t='',g='',**agg))
                if label=='pooled':
                    print(name,h,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'],flush=True)
    save(ROOT/'components.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
