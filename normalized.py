"""Round 10. One physical record per object and start, transient query scores."""
import numpy as np
from asymmetric import norm, PROBES,SLOTS,ortho,save
from bench import imgs
from itertools import combinations

IDX=(np.arange(72)[:,None]+SLOTS)%72

def histograms(bins):
    def hist(img):
        h=np.histogram(img[img>10],bins=bins,range=(0,256))[0]
        return h/h.sum()
    return np.array([[hist(imgs[i,j]) for j in range(72)] for i in range(1,21)])

def normhist(v):
    return np.sqrt(v/v.sum(-1,keepdims=True))

def quant(v):
    return np.rint(v*255).astype(np.uint8)

def sign(v):
    return np.unpackbits(np.packbits(v>=0,axis=-1),axis=-1).astype('f')*2-1

def scores(x,width,bins=0):
    z=x@ortho(x.shape[-1],width)
    z=z/np.abs(z).sum(axis=2,keepdims=True)
    views=(x@ortho(x.shape[-1],width))[:,IDX]
    g=sign(views.mean(2)).transpose(1,2,0)
    if bins:
        h=histograms(bins)
        hg=normhist(quant(h[:,IDX].mean(2))).transpose(1,2,0)
    floor=None
    if bins==15:
        vals=[]
        for j,k in enumerate(SLOTS):
            idx=[i for i in range(4) if i!=j]
            v=(np.roll(z,-k,axis=1)*sign(views[:,:,idx].mean(2))).sum(-1)
            c=(normhist(np.roll(h,-k,axis=1))*normhist(quant(h[:,IDX][:,:,idx].mean(2)))).sum(-1)
            vals.append(.75*v+.25*(1-np.sqrt((1-c).clip(0))))
        floor=np.ceil(np.clip(np.mean(vals,0)-2*np.std(vals,0),0,1)*255).astype(np.uint8).T/255
    out=[]
    for d in PROBES:
        s=np.roll(z,-d//5,axis=1).transpose(1,0,2)@g
        if bins:
            c=normhist(np.roll(h,-d//5,axis=1)).transpose(1,0,2)@hg
            s=.75*s+.25*(1-np.sqrt((1-c).clip(0)))
        out.append(s)
    return np.stack(out),floor

def run(name,sims,floor=0,agree=None):
    for split in range(5):
        dev,test=np.split(np.roll(np.arange(20),-4*split),[8])
        neg=sims[:8,:,dev,:][:,:,:,dev][:,:,~np.eye(8,dtype=bool)]
        t=float(np.quantile(neg,.9975))
        a,b=np.array(list(combinations(test,2))).T
        c=np.array([[i for i in test if i not in pair] for pair in zip(a,b)]).T
        for k,d in enumerate(PROBES):
            s=sims[k]
            def eligible(q,i,j):
                v=s[:,q,i]
                ok=v>s[:,q,j]
                ok &= v>=(floor if np.isscalar(floor) else floor[:,i].reshape(v.shape[0],*([1]*(v.ndim-2)),-1))
                if agree is not None:
                    for part in agree:
                        u=part[k]
                        ok &= (u[:,q,i]>u[:,q,j])&(u[:,q,i]>=.80)
                return np.where(ok,v,-np.inf)
            good=np.concatenate([eligible(a,a,b),eligible(b,b,a)])
            wrong=np.concatenate([eligible(a,b,a),eligible(b,a,b)])
            no=np.maximum(eligible(c,a,b),eligible(c,b,a))
            post=np.sort(no.ravel())[::-1][no.size//100]
            forced=(s[:,a,a]>s[:,a,b]).sum()+(s[:,b,b]>s[:,b,a]).sum()
            yield [name,split,d,t,(good>t).sum(),(wrong>t).sum(),(no>t).sum(),forced,(good>post).sum()]

if __name__=='__main__':
    xs=[np.load('coil-cls.npy'),np.load('features/dinov2.npy')[:,:,:768]]
    a,b=[scores(x,256)[0] for x in xs]
    rows=list(run('both',(a+b)/2,agree=[a,b]))+list(run('mean',(a+b)/2))
    for i,x in enumerate(xs):
        s,_=scores(x,384,16)
        rows+=list(run(f'v{i+1}',[a,b][i]))+list(run(f'hist{i+1}',s))+list(run(f'fixed{i+1}',s,.8))
    rows+=list(run('personal',*scores(xs[0],384,15)))
    save('normalized.csv',rows)
