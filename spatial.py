from roles import (np,BASE,ROOT,NEW,read,galleries,subset,panel,transformed,folds,
                   result,gates,save,inputs,csv,threadpool_limits)
from record64 import compare


def norm(x):
    return x/np.maximum(1e-12,x.sum(-1,keepdims=True))


def descriptor(blob,z):
    signs=np.frombuffer(blob,'u1').reshape(-1,64)[:,:48]
    hist=norm(z[:88:2].reshape(22,2,16).sum(1))
    rec=np.hstack([signs,np.rint(np.sqrt(hist)*255).astype('u1')])
    assert rec.shape==(22,64) and rec.nbytes==1408
    return rec.tobytes()


def compare_record(m,blob,q,probe,independent):
    g=np.frombuffer(blob,'u1').reshape(-1,64)
    neural=np.zeros_like(g)
    neural[:,:48]=g[:,:48]
    x=compare(m,neural.tobytes(),q)[1][:,:,:2]
    a=norm(g[None,:,48:].astype(float)**2)
    b=norm(probe[:,None])
    def hell(p,r):
        return np.sqrt(np.maximum(0,1-(np.sqrt(p*r)).sum(-1)))
    def margins(h):
        if independent:
            return norm(h[:,:,:8]),norm(h[:,:,8:])
        v=h.reshape(*h.shape[:2],4,4)
        return v.sum(-1),v.sum(-2)
    c,d=margins(a)
    e,f=margins(b)
    distances=np.stack([hell(a,b),abs(a-b).sum(-1)/2,hell(c,e),hell(d,f)],axis=2)
    distances[(a.sum(-1)==0)|(b.sum(-1)==0)]=1
    return np.concatenate([x,distances],axis=2)


def descriptors():
    early=read('opposite')
    later=read('final-images')
    z=read('spatial')
    data=[{} for _ in range(3)]
    offset=0
    for i,(c,refs,_,q) in enumerate(galleries()):
        if i<6:
            a=subset(panel(early,i,122),slice(88))
        else:
            a=subset(later,slice(offset,offset+88))
            offset+=136+NEW[c]
        a={k:np.repeat(v[::2],2,axis=0) for k,v in a.items()}
        m,base,b,_=transformed(refs,a,q,'role')
        for j in range(3):
            hist=z['arr_'+str(i)][:,j]
            rec=descriptor(base,hist)
            probe=np.vstack([hist[1:88:2],hist[88:]])
            x=compare_record(m,rec,b,probe,j==0)
            data[j].setdefault(c,[]).append(x)
    return data


def run():
    rows=[]
    prior={(r['category'],float(r['h'])):r for r in csv.DictReader((BASE/'roles.csv').open())
           if r['mode']=='role'}
    for name,d in zip(['quantile','independent','joint','neighbor'],[inputs('role'),*descriptors()]):
        splits=list(folds(d))
        for h in [0,.5]:
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in splits:
                t,g=gates(inner,h)
                r=result(ev,h,t,g)
                if name=='quantile':
                    assert all(int(prior[c,h][k])==r[k] for k in r)
                rows.append(dict(mode=name,h=h,category=c,t=t,g=g,**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for label,parts in pools.items():
                agg={k:sum(a[k] for a in parts) for k in r}
                rows.append(dict(mode=name,h=h,category=label,t='',g='',**agg))
                if label=='pooled':
                    print(name,h,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'])
    save(ROOT/'spatial.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
