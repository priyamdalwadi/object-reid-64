import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from quarter_final import ROOT,compare,encode,save,read,subset,report
from threadpoolctl import threadpool_limits

CUT=4.254668616680733


def features(model,blob,q,aux):
    s,x=compare(model,blob,q)
    idx=s.argmax(1)
    top=np.max(s,1)
    other=np.sort(s,1)[:,:-1]
    med=np.median(other,1)
    mad=np.median(abs(other-med[:,None]),1)
    bank=encode(model,subset(aux,slice(None,None,3)))
    a=compare(model,bank,q)[0]
    b=compare(model,blob,subset(aux,np.arange(len(aux['low']))%3!=0))[0].T[idx]
    def z(t):
        t=np.sort(t,1)[:,-16:]
        return (top-t.mean(1))/np.maximum(1,t.std(1))
    return s,np.column_stack([top,top-other[:,-1],z(a),z(b),
                              (top-med)/np.maximum(1,mad),x[np.arange(len(s)),idx,:2]])


def build():
    aux=read('fit')
    model=read('log-base')
    for i,c in enumerate(['CHAIR']*3+['TABLE','SOFA','LAMP']):
        g=f'known-log-base-{i}' if i<3 else c+'-log-base'
        q=f'known-queries-{i}' if i<3 else c+'-q'
        s,x=features(model,(ROOT/(g+'.bin')).read_bytes(),read(q),aux)
        assert s.shape==(144,22)
        yield c,s,x


def fit(data):
    x=np.vstack([x for c,s,x in data])
    y=np.concatenate([np.r_[(s[:44].argmax(1)==np.arange(44)//2)&(x[:44,1]>0),
                            np.zeros(len(s)-44,bool)] for c,s,x in data])
    return make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced')).fit(x,y)


def rule(data,method):
    def fn(c):
        if method=='learned':
            return fit([r for r in data if r[0]!=c]).decision_function
        return {'original':lambda x:x[:,0],'raw':lambda x:x[:,0],
                'gap':lambda x:x[:,1],'sum':lambda x:x[:,0]+x[:,1]}[method]
    if method=='original':
        return fn(None),CUT
    vals=[]
    for c,s,x in data:
        u=x[44:]
        vals.extend(fn(c)(u)[(u[:,0]>=CUT)&(u[:,1]>0)])
    return fn(None),np.nextafter(max(vals,default=-np.inf),np.inf)


def evaluate(data,f,t,method):
    r=report([(s[:44],s[44:]) for c,s,x in data],max(CUT,t) if method=='raw' else CUT,0)
    ok=[]
    wrong=unknown=0
    for c,s,x in data:
        accept=(x[:,0]>=CUT)&(x[:,1]>0)&(f(x)>=t)
        right=s[:44].argmax(1)==np.arange(44)//2
        ok.extend(right&accept[:44])
        wrong+=int((~right&accept[:44]).sum())
        unknown+=int(accept[44:].sum())
    a=np.array(ok).reshape(-1,2)
    r.update(correct=int(a.sum()),unknown=unknown,wrong_id=wrong,both=int(a.all(1).sum()),
             plus=int(a[:,0].sum()),minus=int(a[:,1].sum()))
    return r


def run():
    data=list(build())
    rows=[]
    for method in ['original','raw','gap','sum','learned']:
        parts=[]
        for cat in sorted(set(c for c,s,x in data)):
            f,t=rule([r for r in data if r[0]!=cat],method)
            r=evaluate([r for r in data if r[0]==cat],f,t,method)
            parts.append(r)
            rows.append(dict(method=method,category=cat,threshold=t,**r))
        agg={k:sum(d[k] for d in parts) for k in r}
        rows.append(dict(method=method,category='pooled',threshold='',**agg))
        print(method,agg)
    save(ROOT/'rejection.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
