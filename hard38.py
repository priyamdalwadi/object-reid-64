from height35 import FRESH,ORDER,ROOT,aloi,banks,features,decode,packed,ANGLES,csv,np
from mix31 import report,boundary,SPLITS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

IDS=ORDER+FRESH
IDX=(np.arange(72)[:,None]+[0,4,10,14])%72

def details():
    sh=np.load(ROOT/'shape34.npy')
    light=np.load(ROOT/'spatial37.npy')[:,:,1,::2].mean(-1)
    size=np.load(ROOT/'size36.npy')
    return dict(center=sh[:,:,[0,4]],light=np.stack([sh[:,:,0],light],-1),
        width=np.clip(sh[:,:,5:].reshape(len(sh),72,4,2).mean(-1)*2**(4*sh[:,:,:1]-2)/4,0,1),
        fixed=np.stack([size[:,:,0]/255,size[:,:,1]],-1))

def block(ids,refs,train):
    x,y,h,blank,_=features(ids)
    h=h[:,:,0]
    q,p=aloi.encode(x,y)
    rec=packed(p,h,np.zeros((len(q),72,3)))
    g=decode(rec[:,:,:48])
    codes=np.unpackbits(rec[:,:,48:60],axis=-1).reshape(len(h),72,16,6)@(2.**np.arange(6))
    z=codes/np.linalg.norm(codes,axis=-1,keepdims=True)
    def near(a,c):
        v=(a@c.reshape(-1,384).T).reshape(len(ids),72,len(c),12).max(-1)
        if train and len(c)==60:
            v[np.arange(60),:,np.arange(60)]=-np.inf
        return v.transpose(1,0,2)
    context=[(near(q,decode(v)),near(g,u)) for u,v in refs]
    j=np.arange(0,72,6 if train else 1)
    out=[]
    for d in ANGLES:
        i=(j+d//5)%72
        def dot(a,b):
            return a[:,i].transpose(1,0,2)@b[:,j].transpose(1,2,0)
        sem=dot(q,g)
        risk=[np.minimum(a[i,:,None],b[j,None]).max(-1) for a,b in context]
        color=1-np.sqrt(np.maximum(0,1-dot(np.sqrt(h),z)))
        base=.75*sem+.25*color-.1*risk[0]-.2*risk[1]
        out.append(np.stack([base,1.5*dot(q[:,:,:256],g[:,:,:256]),3*dot(q[:,:,256:],g[:,:,256:]),
                             color,*risk],-1).astype('f'))
    assert not blank.any()
    return np.stack(out)

def geom(v,train,mode):
    x=v[:,IDX]
    spread=v.shape[-1]==2
    z=np.concatenate([x.min(2),x.max(2)],-1) if spread else x.mean(2)
    code=np.rint(z*255).astype('uint8')
    assert code[0,0].nbytes==4
    j=np.arange(0,72,6 if train else 1)
    g=code[:,j].transpose(1,0,2)[:,None]/255
    rows=[]
    for d in ANGLES:
        q=v[:,(j+d//5)%72].transpose(1,0,2)[:,:,None]
        if spread:
            lo,hi=g[...,:2],g[...,2:]
            err=abs(q-np.clip(q,lo,hi))
            if mode=='fixed':
                err[...,0]*=(lo[...,0]>0)&(q[...,0]>0)
        else:
            err=abs(q-g)
        rows.append(err.astype('f'))
    return np.stack(rows)

def design(base,v,train,mode):
    e=geom(v,train,mode)
    return np.concatenate([base[...,1:],e,e*base[...,1:2],e*base[...,2:3],e*base[...,3:4]],-1)

def fit(a,v,mode):
    f=design(a,v,True,mode)
    s=a[...,0]
    target=np.broadcast_to(np.eye(60,dtype=bool),s.shape)
    hard=np.argsort(np.where(target,-np.inf,s),axis=-1)[...,-3:]
    w=np.full(s.shape,.5/56)
    np.put_along_axis(w,hard,.5/3,axis=-1)
    w[target]=1
    x=f.reshape(-1,f.shape[-1]).astype(float)
    scaler=StandardScaler().fit(x)
    model=LogisticRegression(C=1,max_iter=1500).fit(scaler.transform(x),target.ravel(),sample_weight=w.ravel()/w.mean())
    assert model.n_iter_[0]<1500
    coef=model.coef_[0]/scaler.scale_
    bias=model.intercept_[0]-scaler.mean_@coef
    return coef,bias,(x@coef+bias).std(),s.std()

def pairs(s,t,ids=IDS[180:200]):
    out=[]
    for a,b in [(1,248),(676,942)]:
        i,j=ids.index(a),ids.index(b)
        m=s[9]
        out.extend([int((m[:,i,j]>=t).sum()),int((m[:,j,i]>=t).sum()),
            np.mean([(m[:,u,u]>=t)&(m[:,u,u]>m[:,u,v]) for u,v in [(i,j),(j,i)]])])
    return out

def check(s,w,params):
    cuts=[boundary(s[:2],r,False) for r in [.009,.005,.0025,.001]]
    upper=boundary(s[2:],.01,True)
    *rows,ub=report(s[2:],cuts+[upper])
    for t,row in zip(cuts,rows):
        pair=pairs(s[6],t)
        passed=row[-1] and pair[0]+pair[1]==0 and pair[2]>=.85
        w.writerow([*params,t,*row,*pair,passed,ub[1]])
    print(params,'minimum ceiling',round(ub[1],4),'bear crossings',pairs(s[6],upper)[:3],flush=True)

if __name__=='__main__':
    with aloi.threadpool_limits(1),open('hard38.csv','w',newline='') as f:
        refs=banks(True)
        a=block(IDS[:60],refs,True)
        blocks=[block(IDS[i:i+20],refs,False) for i in range(60,220,20)]
        w=csv.writer(f)
        w.writerow(['mode','mix','threshold','mean','minimum','wrong','far','old_pass','a','b','bear_recall','c','d','second_recall','pass','ceiling_min'])
        for mode,v in details().items():
            coef,bias,sd,orig=fit(a,v[:60],mode)
            learned=np.stack([design(b,v[i:i+20],False,mode)@coef+bias for b,i in zip(blocks,range(60,220,20))])
            check(learned,w,[mode,0])
            check(.5*(learned/sd+np.stack(blocks)[...,0]/orig),w,[mode,.5])
