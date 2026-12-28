from roles import (np,BASE,ROOT,NEW,read,galleries,subset,panel,transformed,folds,
                   result,gates,save,csv,threadpool_limits,encode,features,normalize)


def layouts():
    yield 'cls',[(0,256)]
    for layer,j in [(9,1),(12,3)]:
        yield f'mean{layer}',[(j,256)]
        yield f'stats{layer}',[(j,128),(j+1,128)]
        yield f'cls_mean{layer}',[(0,128),(j,128)]
        yield f'cls_stats{layer}',[(0,128),(j,64),(j+1,64)]


def projection(views,means,layout,proj,gallery):
    blocks=[]
    start=0
    for j,n in layout:
        a=normalize(views[:,j]-means[j])
        if gallery:
            a=normalize(a.reshape(-1,2,a.shape[1]).mean(1))
        blocks.append(a@proj[:,start:start+n])
        start+=n
    assert start==256
    return np.hstack(blocks)


def inputs():
    d={name:{} for name,_ in layouts()}
    early=read('opposite')
    later=read('final-images')
    prof=read('distribution')
    tok=read('tokens')
    offset=0
    cosine=[]
    for i,(c,refs,_,q) in enumerate(galleries()):
        if i<6:
            a=subset(panel(early,i,122),slice(88))
        else:
            a=subset(later,slice(offset,offset+88))
            offset+=136+NEW[c]
        z=prof['arr_'+str(i)]
        t=tok['arr_'+str(i)]
        assert len(t)==len(z)+48
        original=np.vstack([a['low'],q['low'][44:],refs['low']])
        cosine.extend((t[:,0]*original).sum(1))
        t[:,0]=original
        train=t[-48:]
        g=t[:88:2]
        query=np.vstack([t[1:88:2],t[88:-48]])
        a={k:np.repeat(v[::2],2,axis=0) for k,v in a.items()}
        m,base,b,_=transformed(refs,a,q,'role')
        rec=encode(base,z,'quantile')
        probe=np.vstack([z[1:88:2],z[88:]])
        for name,layout in layouts():
            packed=np.frombuffer(rec,'u1').reshape(-1,64).copy()
            gp=projection(g,train[::2].mean(0),layout,m['low_proj'],True)
            qp=projection(query,train[1::2].mean(0),layout,m['low_proj'],False)
            if name!='cls':
                packed[:,:32]=np.packbits(gp>=0,axis=1)
            blob=packed.tobytes()
            assert len(blob)==1408
            x=features(m,blob,b,probe,'quantile')[:,:,:6]
            bits=np.unpackbits(np.frombuffer(blob,'u1').reshape(-1,64)[:,:32],axis=1).astype(float)*2-1
            dot=normalize(qp).astype(float)@bits.T/16
            if name=='cls':
                assert np.max(abs(x[:,:,0]-dot))<1e-5
            else:
                x[:,:,0]=dot
            d[name].setdefault(c,[]).append(x)
    print('minimum recomputed CLS cosine',min(cosine),flush=True)
    assert min(cosine)>.999
    return d


def run():
    rows=[]
    prior={(r['category'],float(r['h'])):r for r in csv.DictReader((BASE/'roles.csv').open())
           if r['mode']=='role'}
    for name,data in inputs().items():
        splits=list(folds(data))
        for h in [0,.5]:
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in splits:
                t,g=gates(inner,h)
                r=result(ev,h,t,g)
                if name=='cls':
                    assert all(int(prior[c,h][k])==r[k] for k in r)
                rows.append(dict(mode=name,h=h,category=c,t=t,g=g,**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for label,parts in pools.items():
                agg={k:sum(a[k] for a in parts) for k in r}
                rows.append(dict(mode=name,h=h,category=label,t='',g='',**agg))
                if label=='pooled':
                    print(name,h,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'],flush=True)
    save(ROOT/'tokens.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
