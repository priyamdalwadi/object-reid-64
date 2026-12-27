"""Matched retrospective controls for the grayscale manuscript."""
import numpy as np
import aloi,csv
from nonlinear import dataset
from verify_common import appearance,encode,decode
from product import variants
from asymmetric import norm,PROBES
from normalized import IDX
from transfer27 import SPLITS,decisions
from texture import threshold

def semantic(name,x,y):
    if name=='orthogonal':
        q,b=encode(x,y)
        return q,decode(b)
    qs,gs=[],[]
    for z,k,w in [(x,256,2/3),(y,128,1/3)]:
        if name=='independent':
            p=z@np.random.default_rng(2026).normal(size=(z.shape[-1],k)).astype('f')
            q=p/np.abs(p).sum(-1,keepdims=True)
            g=decode(np.packbits(p[:,IDX].mean(2)>=0,axis=-1))
        else:
            q=z
            g=next(a for method,a in variants(z[:54],z,k//2) if method=='pq256')
            g=norm(g.reshape(z.shape))
        qs.append(q*w)
        gs.append(g)
    return np.concatenate(qs,-1),np.concatenate(gs,-1)

def run():
    train,test=dataset()
    path=aloi.ROOT/'gray42.npz'
    if not path.exists():
        pix=aloi.inputs()
        x,y=aloi.embeddings(pix)
        np.savez(path,x=x,y=y,pix=pix)
    f=np.load(path)
    x,y=[np.concatenate([train[i],test[i],f[k]]) for i,k in enumerate(['x','y'])]
    h=np.array([[appearance(im) for im in row] for row in np.concatenate([test[2],f['pix']])])
    z=np.rint(h[:,IDX].mean(2)*255).astype('uint8')
    z=np.sqrt(z/z.sum(-1,keepdims=True))
    def original(filename):
        with open(filename) as stream:
            return [[int(row[k]) for k in ['correct','wrong','false_accept']] for row in csv.DictReader(stream)
                    if row.get('method','bothmin-0-0.75')=='bothmin-0-0.75']
    with open('gray-controls.csv','w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow('dataset method reference cutoff split angle correct wrong false_accept'.split())
        for method in ['orthogonal','independent','pq']:
            qs,gs=semantic(method,x,y)
            q,g=qs[54:],gs[54:]
            def bank(a,b):
                return (a@b[:54,::6].reshape(648,-1).T).reshape(54,72,54,12).max(-1)
            a,b=bank(q,gs),bank(g,qs)
            total=[]
            for d in PROBES:
                def dot(v,w):
                    return np.roll(v,-d//5,axis=1).transpose(1,0,2)@w.transpose(1,2,0)
                s=.75*dot(q,g)
                for k in range(2):
                    s+=.125*(1-np.sqrt(np.maximum(0,1-dot(np.sqrt(h[:,:,k]),z[:,:,k])))).astype('f')
                risk=np.stack([np.minimum(a[:,(j+d//5)%72,None],b[None,:,j]).max(-1) for j in range(72)])
                total.append([s,s-.3*risk])
            for use,arr in enumerate(np.stack(total,1).astype(float)):
                cal=arr[:,:,:14,:14]
                t=.5*(threshold(cal)+np.quantile(np.diagonal(cal[9],axis1=1,axis2=2),.15))
                for label,offset,filename in [('COIL20',14,'common.csv'),('ALOI',34,'aloi.csv')]:
                    rows=[]
                    for j,pool in enumerate(SPLITS):
                        for d,m in zip(PROBES,arr):
                            counts=[int((v>=t).sum()) for v in decisions(m,pool+offset)]
                            rows.append(counts)
                            writer.writerow([label,method,use,t,j,d,*counts])
                    if use and method=='orthogonal':
                        expected=original(filename)
                        if label=='ALOI':
                            expected=np.array(expected).reshape(12,5,3).transpose(1,0,2).reshape(-1,3).tolist()
                        assert rows==expected,(np.array(rows)-expected).max()
                    v=np.array(rows).reshape(5,12,3)
                    print(label,method,use,t, v[:,9,0].mean()/95.04,v[:,:,2].max()/475.2,flush=True)
if __name__=='__main__':
    with aloi.threadpool_limits(1): run()
