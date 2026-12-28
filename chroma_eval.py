from stability import (np,read,model,report,measure,fit,threadpool_limits,
                       StandardScaler,LogisticRegression,ROOT,save)
from stability64 import enroll,features
from sklearn.neural_network import MLPClassifier


def batch(d,m,i):
    a={k:v[:,(i+np.arange(4)*3)%12].reshape(-1,v.shape[-1]) for k,v in d.items()}
    q={k:v[1::2] for k,v in a.items()}
    z=np.frombuffer(enroll(a,m,False),'u1').reshape(-1,64)
    hist=a['hist'][::2].reshape(-1,2,12).mean(1)
    keep=np.r_[0:20,24:36,40:60]
    rec=np.hstack([z[:,keep],np.rint(255*np.sqrt(hist)).astype('u1')])
    assert rec.nbytes==len(z)*64
    expanded=np.zeros_like(z)
    expanded[:,keep]=rec[:,:52]
    x=features(m,expanded.tobytes(),q,False)
    r=rec[:,52:].astype(float)/255
    y=np.sqrt(q['hist'])
    diff=abs(y[:,None]-r[None,:])
    h=np.stack([y@r.T,diff.sum(2),diff.max(2),diff[:,:,:8].sum(2)],axis=2)
    return np.concatenate([x[:,:,:11],h,x[:,:,11:]],axis=2)


def fitted(x,y,mlp):
    scale=StandardScaler().fit(x)
    clf=(MLPClassifier(hidden_layer_sizes=(16,),alpha=1,max_iter=60,tol=0,n_iter_no_change=65,random_state=2026)
         if mlp else LogisticRegression(max_iter=1000))
    clf.fit(scale.transform(x),y,sample_weight=np.where(y,3.,1.))
    def predict(a):
        z=scale.transform(a[:,:,:x.shape[1]].reshape(-1,x.shape[1]))
        if mlp:
            z=np.maximum(z@clf.coefs_[0]+clf.intercepts_[0],0)
            s=z@clf.coefs_[1]+clf.intercepts_[1]
        else:
            s=clf.decision_function(z)
        return s.reshape(a.shape[:2])
    return predict


def trials(z,v,floor):
    mats=[]
    for i in range(35):
        r=np.r_[8*i:8*i+5,8*i+7]
        ix=np.ix_(r,[4*i,4*i+1])
        scores=z[ix].copy()
        bad=v[ix]<floor
        drop=bad[np.arange(6),scores.argmax(1)]
        scores[bad]=-1e10
        # Preserve all individual nonmate scores separately for the floor.
        pair=scores.copy()
        scores[drop]=-1e10
        mats.append((scores[:4],scores[4:],pair))
    k,u,_=measure([(a,b) for a,b,p in mats])
    raw=measure([(p[:4],p[4:]) for a,b,p in mats])[2]
    return k,u,raw


def main():
    from calibration import counts
    d=read('stability')
    d['hist']=np.load(ROOT/'chroma.npy')
    groups=[{k:v[i*140:(i+1)*140] for k,v in d.items()} for i in range(3)]
    rows=[]
    for i in range(3):
        tr,a,b=groups[(i+1)%3],groups[(i+2)%3],groups[i]
        m=model(tr)
        m['low_proj'][:,160:]=0
        m['sig_proj'][:,96:]=0
        ix=np.arange(280)[:,None]//2
        q=ix//4==np.arange(140)//4
        x=np.vstack([batch(tr,m,j)[q] for j in range(12)])
        y=np.tile((ix==np.arange(140))[q],12)
        cal,ev=batch(a,m,0),batch(b,m,0)
        for mlp in [False,True]:
            visual=fitted(x[:,:15],y,mlp)
            joined=fitted(x,y,mlp)
            vc,ve=visual(cal),visual(ev)
            floor=np.quantile(vc[np.arange(280),ix.ravel()].reshape(35,8)[:,:4],.05)
            for label,p,low in [('visual',visual,-np.inf),('all',joined,-np.inf),('veto',joined,floor)]:
                t,g=fit(trials(p(cal),vc,low),'joint')
                pred=p(ev)
                stats=trials(pred,ve,low)
                r=counts(stats,'joint',t,g)
                rank=measure([(p0[:4],p0[4:]) for p0 in
                              [pred[np.ix_(np.r_[8*j:8*j+5,8*j+7],[4*j,4*j+1])] for j in range(35)]])[0][3].sum()
                rows.append(dict(mlp=mlp,mode=label,group=i,t=t,g=g,floor=low,rank=int(rank),absent=70,**r))
    for mlp in [False,True]:
        for mode in ['visual','all','veto']:
            s=[b for b in rows if b['mode']==mode and b['mlp']==mlp]
            agg={k:sum(z[k] for z in s) for k in ['rank','absent',*r]}
            rows.append(dict(mlp=mlp,mode=mode,group='pooled',t='',g='',floor='',**agg))
            print(mlp,mode,agg)
    save(ROOT/'chroma.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
