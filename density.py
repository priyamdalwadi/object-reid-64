"""Gallery context derived entirely from the serialized entries."""
from candidate import (np,BASE,ROOT,csv,save,masked,trials,adjust,MASK,outcomes,
                       audit,threadpool_limits,load_inputs,candidate_scores)
from gallery_cal import thresholds,measurements,query_offsets


def records(pack,values):
    r=pack[-1].copy()
    ok=r.any(1)
    r[:,32:44]=np.concatenate([r[:,32:48].reshape(-1,4,4),r[:,48:56].reshape(-1,4,2)],2)[:,[0,3]].reshape(-1,12)
    r[ok,44:56]=np.packbits(values[::2].reshape(-1,2,96).mean(1)>=0,axis=1)[ok]
    assert r.shape==(140,64) and r.dtype==np.uint8
    return r


def density(blob,model,scale):
    r=np.frombuffer(blob,'u1').reshape(22,64)
    ok=r.any(1)
    i,j=np.triu_indices(22,1)
    def dot(a,b):
        z=2.*np.unpackbits(r[:,a:b],axis=1)-1
        return (z[i]*z[j]).mean(1)
    geom=r[:,58:].astype(float)
    delta=geom[i]-geom[j]
    app=r[:,32:44].astype(float).reshape(-1,2,6)
    d=np.column_stack([abs(delta[:,1]-delta[:,0]),abs(delta[:,:2].mean(1)),
                       abs(delta[:,2:]).mean(1),abs(app[i]-app[j]).mean(1)])
    x=np.column_stack([dot(0,20),dot(20,32),np.log1p(d/scale),dot(44,56)])
    s=np.full((22,22),MASK)
    s[i,j]=s[j,i]=masked(model,(x,ok[i]&ok[j]))
    assert (np.diag(s)==MASK).all() and (s[~ok]==MASK).all()
    ordered=np.sort(s,axis=1)
    return {k:np.where(ordered[:,-k]>MASK,ordered[:,-k:].mean(1),0.) for k in (1,4)},ok


def context(r,n,model,scale):
    result=[]
    for j in range(n):
        g=r[(j+np.arange(22))%140]
        a,ok=density(g.tobytes(),model,scale)
        if j==0:
            b,_=density(g[::-1].tobytes(),model,scale)
            assert all(np.allclose(a[k],b[k][::-1]) for k in a)
        result.append((a,ok))
    return result


def apply(block,ctx,k,w):
    return [(adjust(a,w*d[k]),adjust(b,w*d[k]),n,ids)
            for (a,b,n,ids),(d,ok) in zip(block,ctx)]


def run():
    rows=[]
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'two-way-gates.csv').open())
           if r['limit']=='24' and r['beta']=='0.5'}
    modes=[(1,0)]+[(k,w) for k in [1,4] for w in [.125,.25,-.125,-.25]]
    for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in load_inputs(True,True):
        ctx=[]
        blocks=[]
        for data,(pack,values),n in zip([ca,ev],packs,[1,140]):
            ctx.append(context(records(pack,values),n,model,scale))
            q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
            off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
            s=adjust(masked(model,data),.25*off['maximum'])
            blocks.append(trials(np.where(data[1],s-.25*q[:,None],s),n))
        for k,w in modes:
            cal=apply(blocks[0],ctx[0],k,w)
            _,u,p=measurements([cal[0][:2]])
            t,h=thresholds(p,u,24)
            block=apply(blocks[1],ctx[1],k,w)
            hit,err,(_,idx,top,second,_,_,right)=outcomes(block,t,h)
            win=np.where(top>second,idx[:,:,-1],-1)
            if not w:
                ref=win.copy()
            dense=np.array([a[k]>np.median(a[k][ok]) for a,ok in ctx[1]])
            high=np.take_along_axis(dense,win[:,44:].clip(0),1)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if not w:
                    assert all(d[key]==int(prior[scope,str(i)][key]) for key in d)
                assert err[:n].sum()==d['unknown'] and hit[:n].sum()==d['correct']
                d.update(known_flips=(win[:n,:44]!=ref[:n,:44]).sum(),
                         absent_flips=(win[:n,44:]!=ref[:n,44:]).sum(),
                         dense_unknown=(high[:n]&err[:n]).sum(),other_unknown=(~high[:n]&err[:n]).sum())
                rows.append(dict(k=k,weight=w,scope=scope,panel=i,t=t,h=h,**d))
        print(i,flush=True)
    for k,w in modes:
        for scope in ['first','all']:
            group=[r for r in rows if (r['k'],r['weight'],r['scope'])==(k,w,scope)]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[6:]}
            rows.append(dict(k=k,weight=w,scope=scope,panel='pooled',t='',h='',**d))
            print(k,w,scope,d['correct'],d['unknown'],d['false_pairs'],d['wrong'],d['rank'])
    save(ROOT/'density.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
