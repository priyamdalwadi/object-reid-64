"""From CameraLab, using archived gates and the same sklearn environment."""
from aspect_hinge import (np,fit,data,read,inputs,path,sha256,decide,ROOT,CATS,
                          ANGLES,save,threadpool_limits)
from neighbor_profile import table


def run(cat,fold):
    def gate(name,key,val):
        r,=[r for r in table(name+'-audit') if r[key]==cat and int(r['fold'])==fold and val(r)]
        return float(r['t']),float(r['h']),r
    t,h,_=gate('category-drop','omit',lambda r:True)
    u,k,ref=gate('aspect-hinge','category',lambda r:r['width']=='18' and r['role']=='refit')
    cal,test=read(cat,fold)
    with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
        def block(j,v):
            g,q=z[f'buf{j}'],z[f'q{j}']
            assert sha256(g.tobytes()).hexdigest()==base[f'order{j}']
            n=len(g)
            idx=2*v[-1]+np.arange(2*n)%2
            ids=(np.arange(n)[:,None]+np.arange(22))%n
            a=q[idx,-1,None]+1
            b=g[ids,23][:,None,:]/42.5-2
            return data(v,g,q)[0],(a<0)^(b<0),(abs(a)<=.05)|(abs(b)<=.05)
        x,r,_=map(np.stack,zip(*(block(j,v) for j,v in enumerate(cal))))
        m=np.stack([v[1] for v in cal])
        model=fit(x.reshape(-1,18),~m.ravel())
        raw=model(x)
        ok=decide(raw,u,k)[3]
        assert (raw[m]>=u).sum()==int(ref['false_pairs'])
        assert (ok&m.all(-1)).sum()==int(ref['unknown'])
        assert (r&~m).any() and (r&m).any()
        for j,v in enumerate(test):
            s,m,c,lead,_=v
            x,route,border=block(j+24,v)
            raw=model(x)
            best,_,gap,new=decide(raw,u,k)
            orig=s.argmax(2)
            def pick(a):
                return np.take_along_axis(a,orig[...,None],-1)[...,0]
            old=(s.max(2)>=t)&(c>=h)
            use=pick(route)
            disagree=(best!=orig)|(gap<=0)
            final=np.where(use,new&~disagree,old)
            pairs=np.where(route,raw>=u,s>=t)
            assert pick(pairs)[final].all()
            match=np.pad(lead,((0,0),(0,len(s)*2-44)))
            absent=m.all(2)
            for scope,n in [('first',1),('all',len(s))]:
                def count(a):
                    return a[:n].sum()
                rows.append(dict(category=cat,fold=fold,start=ANGLES[j],scope=scope,
                    cal_positive=(r&~np.stack([v0[1] for v0 in cal])).sum(),
                    routed=count(use),border=count(pick(border)),disagree=count(use&disagree),
                    forced=count(use&disagree&new),known=count(~absent),absent=count(absent),
                    pairs=count(m),false_pairs=count(m&pairs),correct=count(final&match),
                    wrong=count(final&~match&~absent),unknown=count(final&absent),
                    gained=count(match&final&~old),lost=count(match&old&~final),
                    added=count(absent&final&~old),prevented=count(absent&old&~final)))


if __name__=='__main__':
    rows=[]
    with threadpool_limits(1):
        for cat in CATS:
            for fold in range(2):
                run(cat,fold)
    save(ROOT/'thin-route.csv',rows)
