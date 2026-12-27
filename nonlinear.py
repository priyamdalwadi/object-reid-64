import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from asymmetric import save,norm,PROBES,ortho
from normalized import IDX,sign,quant,normhist
from thresholds import ceiling
from texture import threshold,images
from reflection import fixed

def dataset():
    e=np.load('features/ext.npz')
    tr=np.arange(len(e['images']))%5!=0
    return ((e['features'][tr],np.load('features/siglip_external.npy'),e['images'][tr]),
           (np.concatenate([e['features'][~tr],np.load('coil-cls.npy')]),np.load('features/siglip2.npy'),images()))

def project(x,width):
    z=x@ortho(x.shape[-1],width)
    q=z/np.abs(z).sum(-1,keepdims=True)
    views=z[:,IDX]
    stable=np.mean([(np.roll(q,-off,axis=1)*sign(np.delete(views,j,axis=2).mean(2))).sum(-1)
                    for j,off in enumerate((0,4,10,14))],axis=0)
    return q,sign(views.mean(2)),quant(stable.clip(0,1))/255

def design(data,stable,step):
    x,y,pix=data
    def hist(img):
        h=np.histogram(img[img>10],bins=14 if stable else 16,range=(0,256))[0]
        return h/h.sum()
    h=np.array([[hist(im) for im in row] for row in pix])
    g=normhist(quant(h[:,IDX].mean(2)))
    v=project(x,256)
    w=project(y,128)
    for d in PROBES:
        def score(q,g):
            return np.roll(q,-d//5,axis=1)[:,::step].transpose(1,0,2)@g[:,::step].transpose(1,2,0)
        a=score(*v[:2])
        b=score(*w[:2])
        c=1-np.sqrt((1-score(normhist(h),g)).clip(0))
        cols=[a,b,c,abs(a-b),abs(a-c),abs(b-c),np.minimum(np.minimum(a,b),c),a*b,b*c,a*c]
        if stable:
            cols.extend(np.broadcast_to(u[2][:,::step].T[:,None,:],a.shape) for u in [v,w])
        yield np.stack(cols,axis=-1).astype('f')

def models(data):
    n=data.shape[-2]
    y=np.broadcast_to(np.eye(n,dtype=bool),data.shape[:-1])
    initial=data[...,0]*.5+.25*(data[...,1]+data[...,2])
    idx=np.argsort(np.where(y,-np.inf,initial),axis=-1)[...,-5:]
    weights=np.full(initial.shape,.5/(n-6))
    np.put_along_axis(weights,idx,.1,axis=-1)
    weights[y]=1
    weights/=weights.mean()
    x=data.reshape(-1,data.shape[-1])
    for name in ['mono','boost','lr']:
        if name=='lr':
            m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))
            m.fit(x,y.ravel(),logisticregression__sample_weight=weights.ravel())
        else:
            m=HistGradientBoostingClassifier(max_depth=3,max_iter=100,early_stopping=False,
                l2_regularization=1,random_state=2026,
                monotonic_cst=[1]*3+[0]*(x.shape[1]-3) if name=='mono' else None)
            m.fit(x,y.ravel(),sample_weight=weights.ravel())
        yield name,m

def run():
    train,test=dataset()
    rows=[]
    with open('nonlinear-bounds.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['method','diagnostic_max_recall','max_false'])
        for stable in [False,True]:
            a=np.stack(list(design(train,stable,6)))
            b=np.stack(list(design(test,stable,1)))
            for label,m in models(a):
                name=label+str(int(stable))
                s=m.decision_function(b.reshape(-1,b.shape[-1])).reshape(b.shape[:-1])
                cal=s[:,:,:14,:14]
                evals=s[:,:,14:,14:]
                bound=ceiling(s)
                print(name,bound)
                writer.writerow([name,*bound])
                rows.extend(fixed(name,evals,threshold(cal)))
                rows.extend(fixed(name+'-pos',evals,np.quantile(cal[9,:,np.arange(14),np.arange(14)],.15)))
    save('nonlinear.csv',rows)
if __name__=='__main__':
    with threadpool_limits(limits=3): run()
