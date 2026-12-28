from turn_adapt import (np,ROOT,data,rows,setup,gallery,inputs,adapt,learn,summary,fit,
                        measurements,save,threadpool_limits)
from quarter_final import BASE
from calibration import counts


def groups():
    d=data('turn-dev')
    ids=np.loadtxt(BASE/'turn-dev.csv',delimiter=',',dtype=int).T.ravel().tolist()
    q=np.loadtxt(BASE/'quartets.csv',delimiter=',',skiprows=1,usecols=[1,2,3,4],dtype=int)
    assert sorted(ids)==sorted(q.ravel()) and len(set(ids))==420
    idx=np.array([ids.index(k) for k in q.ravel()])
    return [rows(d,(4*p[:,None]+np.arange(4)).ravel()) for p in np.split(idx,3)]


def scores(d,args,pipe):
    m,keep,views,mode=args
    g=gallery(m,keep,d,views,mode)
    x=inputs(m,keep,g,rows(d,slice(1,None,2)),mode)
    s=pipe.decision_function(x.reshape(-1,x.shape[-1])).reshape(x.shape[:2])
    return [(s[i*8:i*8+4,i*4:i*4+2],s[[8*i+4,8*i+7],i*4:i*4+2]) for i in range(len(s)//8)]


def measure(mats):
    from calibration import stats
    k,u=map(np.vstack,zip(*mats))
    y=np.arange(len(k))//2%2
    return stats(k,y),stats(u,-1),np.r_[k[np.arange(len(k)),1-y],u.ravel()]


def report(mats,t,g):
    d=measure(mats)
    r=counts(d,'joint',t,g)
    (s,gap,_,correct),u,_=d
    ok=(s>=t)&(gap>=g)&correct
    return dict(plus=int(ok[::2].sum()),minus=int(ok[1::2].sum()),
                both=int(ok.reshape(-1,2).all(1).sum()),rank=int(correct.sum()),absent=len(u[0]),**r)


def run():
    p=groups()
    out=[]
    for width in [48,46,32]:
        for hard in [False,True]:
            parts=[]
            for i in range(3):
                tr=p[(i+1)%3]
                args=adapt(tr,width,2,False) if width!=32 else (*setup(32),2,'full')
                if width==32:
                    for k in ['low','sig']:
                        args[0][k+'_mean']=tr[k][::2].mean(0)
                pipe=learn(tr,args,hard)
                parts.append((scores(p[(i+2)%3],args,pipe),scores(p[i],args,pipe)))
            for rule in ['raw','joint']:
                rs=[]
                meta=dict(width=width,hard=hard,rule=rule)
                for i,(cal,ev) in enumerate(parts):
                    t,g=fit(measure(cal),rule)
                    for j,m in enumerate([ev,ev[:17],ev[17:]]):
                        r=report(m,t,g)
                        if not j:
                            rs.append(r)
                        out.append(dict(**meta,group=i,stratum=['all','early','late'][j],cut=t,gap=g,**r))
                total={k:sum(v[k] for v in rs) for k in rs[0]}
                out.append(dict(**meta,group='pooled',stratum='all',cut='',gap='',**total))
                print(width,hard,rule,total['correct'],total['unknown'],total['false_pairs'],total['rank'])
    save(ROOT/'pairs90.csv',out)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
