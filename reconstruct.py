from time import perf_counter
from roles import (np,BASE,ROOT,NEW,read,galleries,subset,panel,transformed,folds,
                   result,gates,save,csv,threadpool_limits,encode,features,normalize)
from limits import measurements,optimum

MODES=['original','decoded','refined','qr','projected','full']


def decode(sign,p):
    return normalize(sign@p.T)


def improve(x,p,start):
    s=start.copy()
    dot=x@p
    gram=p.T@p
    state=s@gram
    n=(s*state).sum(1)
    num=(dot*s).sum(1)
    flips=0
    for sweep in range(8):
        last=flips
        for j in range(p.shape[1]):
            delta=-2*s[:,j]
            new_num=num+delta*dot[:,j]
            new_n=n+2*delta*state[:,j]+4*gram[j,j]
            use=new_num/np.sqrt(new_n)>num/np.sqrt(n)+1e-10
            if use.any():
                state[use]+=delta[use,None]*gram[j]
                s[use,j]*=-1
                num[use]=new_num[use]
                n[use]=new_n[use]
                flips+=int(use.sum())
        if last==flips:
            break
    cosine=(decode(s,p)*x).sum(1)
    np.testing.assert_allclose(num/np.sqrt(n),cosine,atol=1e-9)
    assert np.all(cosine+1e-9>=(decode(start,p)*x).sum(1))
    return s,flips,sweep+1


def orthogonal(p):
    q,r=np.linalg.qr(p,mode='reduced')
    return q*np.where(np.diag(r)<0,-1,1)


def setup():
    early=read('opposite')
    later=read('final-images')
    prof=read('distribution')
    offset=0
    for i,(c,refs,_,q) in enumerate(galleries()):
        if i<6:
            a=subset(panel(early,i,122),slice(88))
        else:
            a=subset(later,slice(offset,offset+88))
            offset+=136+NEW[c]
        a={k:np.repeat(v[::2],2,axis=0) for k,v in a.items()}
        m,base,b,_=transformed(refs,a,q,'role')
        z=prof['arr_'+str(i)]
        rec=encode(base,z,'quantile')
        probe=np.vstack([z[1:88:2],z[88:]])
        control=features(m,rec,b,probe,'quantile')[:,:,:6]
        yield i,c,refs,a,m,b,rec,control


def inputs():
    data={mode:{} for mode in MODES}
    logs=[]
    for i,c,refs,a,m,b,rec,control in setup():
        variants={mode:control.copy() for mode in MODES}
        raw=np.frombuffer(rec,'u1').reshape(22,64)
        for j,(k,lo,hi) in enumerate([('low',0,32),('sig',32,48)]):
            p=m[k+'_proj'].astype(float)
            x=normalize(normalize(a[k][::2]-refs[k][::2].mean(0)).reshape(22,2,-1).mean(1)).astype(float)
            q=normalize(b[k]-m[k+'_mean']).astype(float)
            for mode in MODES[1:]:
                if mode in ('full','projected'):
                    u,v=(x,q) if mode=='full' else (x@p,q@p)
                    packed=normalize(u).astype('f').tobytes()
                    u=np.frombuffer(packed,'f').reshape(22,-1)
                    variants[mode][:,:,j]=normalize(v)@u.T
                    continue
                proj=orthogonal(p) if mode=='qr' else p
                s=np.unpackbits(raw[:,lo:hi],axis=1).astype(float)*2-1
                if mode=='qr':
                    s=np.where(x@proj>=0,1.,-1.)
                start=perf_counter()
                flips=sweeps=0
                if mode in ('refined','qr'):
                    s,flips,sweeps=improve(x,proj,s)
                elapsed=perf_counter()-start
                if mode=='qr':
                    assert flips==0
                code=np.packbits(s>0,axis=1)
                assert code.nbytes==22*(hi-lo)
                restored=np.unpackbits(code,axis=1).astype(float)*2-1
                np.testing.assert_array_equal(s,restored)
                decoded=decode(restored,proj)
                variants[mode][:,:,j]=q@decoded.T
                logs.append(dict(panel=i,category=c,block=k,method=mode,
                                 cosine=float((x*decoded).sum(1).mean()),
                                 flips=flips,sweeps=sweeps,search_ms=elapsed*1000))
        for mode,x in variants.items():
            data[mode].setdefault(c,[]).append(x)
    save(ROOT/'reconstruction-log.csv',logs)
    for k in ['low','sig']:
        for name in ['decoded','refined','qr']:
            parts=[r for r in logs if r['block']==k and r['method']==name]
            print(k,name,np.mean([r['cosine'] for r in parts]),sum(r['flips'] for r in parts))
    return data


def run():
    rows=[]
    prior={(r['category'],float(r['h'])):r for r in csv.DictReader((BASE/'roles.csv').open())
           if r['mode']=='role'}
    for name,data in inputs().items():
        splits=list(folds(data))
        pooled=measurements(sum([v for _,_,v in splits],[]))
        size={'projected':1552,'full':6160}.get(name,64)
        for h in [0,.5]:
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in splits:
                t,g=gates(inner,h)
                r=result(ev,h,t,g)
                if name=='original':
                    assert all(int(prior[c,h][k])==r[k] for k in r)
                rows.append(dict(mode=name,size=size,h=h,category=c,t=t,g=g,bound='',**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for label,parts in pools.items():
                agg={k:sum(a[k] for a in parts) for k in r}
                bound=optimum(pooled,'sum' if h else 'raw')[0] if label=='pooled' else ''
                rows.append(dict(mode=name,size=size,h=h,category=label,t='',g='',bound=bound,**agg))
                if label=='pooled':
                    print(name,h,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'],bound,flush=True)
    save(ROOT/'reconstruction.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
