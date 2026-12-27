"""Reflection controls. No test-dependent fitting."""
import numpy as np
from normalized import IDX, imgs, norm, ortho, histograms, normhist, quant, sign, save, PROBES
from asymmetric import measure

def mirrored():
    return norm(np.load('coil-cls.npy')+np.load('features/mirror.npy'))

def profiles(img):
    active=np.flatnonzero((img>10).any(axis=1))
    crop=img[active[0]:active[-1]+1]
    def bands(n):
        for b in np.array_split(crop,n):
            v=b[b>10]
            yield v if len(v) else np.array([0])
    return np.r_[[np.mean(b) for b in bands(8)],
                 np.concatenate([np.quantile(b,[.125,.375,.625,.875]) for b in bands(4)]),
                 np.quantile(crop[crop>10],(np.arange(8)+.5)/8),[np.median(b) for b in bands(8)]]/255

def fixed(name,scores,t,lead=0):
    for split in range(5):
        ids=np.roll(np.arange(20),-4*split)[8:]
        for d,s in zip(PROBES,scores):
            yield [name,split,d,t,*measure(s[:,ids][:,:,ids],np.nextafter(t,-np.inf),lead)]

def photometric(h,p):
    hg=normhist(quant(h[:,IDX].mean(2))).transpose(1,2,0)
    g=(quant(p[:,IDX].mean(2))/255).transpose(1,0,2)
    for d in PROBES:
        q=np.roll(p,-d//5,axis=1).transpose(1,0,2)
        c=normhist(np.roll(h,-d//5,axis=1)).transpose(1,0,2)@hg
        diff=abs(q[:,:,None,:]-g[:,None,:,:])
        yield (1-np.sqrt((1-c).clip(0)),*[1-diff[...,a:b].mean(axis=-1) for a,b in [(0,8),(8,24),(24,40)]])

def visual(x,two=False):
    z=x@ortho(384,384)
    g=z[:,IDX].mean(axis=2)
    if two:
        q=np.digitize(norm(g)[:,:,:192],[-1/np.sqrt(384),0,1/np.sqrt(384)])
        packed=np.packbits(np.stack([q>>1,q&1],axis=-1).reshape(20,72,-1),axis=-1)
        b=np.unpackbits(packed,axis=-1).reshape(20,72,-1,2)
        r=norm(np.array([-1.51,-.45,.45,1.51])[2*b[...,0]+b[...,1]])
        query=norm(z[:,:,:192])
    else:
        packed=np.packbits(g>=0,axis=-1)
        r=np.unpackbits(packed,axis=-1).astype('f')*2-1
        query=z/np.abs(z).sum(-1,keepdims=True)
    assert packed[0,0].nbytes==48
    return np.stack([np.roll(query,-d//5,axis=1).transpose(1,0,2)@r.transpose(1,2,0) for d in PROBES])

def run():
    x=mirrored()
    profiles_arr=np.array([[profiles(imgs[i,v]) for v in range(72)] for i in range(1,21)])
    h16,means,quart,med=np.stack(list(photometric(histograms(16),profiles_arr)),axis=1)
    h8=np.stack([s[0] for s in photometric(histograms(8),profiles_arr)])
    v=visual(x)
    rows=list(fixed('mirror',.75*v+.25*h16,.8))
    rows+=list(fixed('two',.75*visual(x,True)+.25*h16,.8))
    rows+=list(fixed('bands',.75*v+.15*h8+.10*means,.82,.05))
    rows+=list(fixed('quart',.75*v+.25*quart,.82))
    rows+=list(fixed('med',.75*v+.25*med,.82))
    save('reflection.csv',rows)
if __name__=='__main__': run()
