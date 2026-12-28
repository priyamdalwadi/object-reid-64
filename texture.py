from itertools import combinations
import numpy as np
from skimage.feature import local_binary_pattern
from extract_texture import images
from asymmetric import save,PROBES,norm,ortho
from normalized import IDX,quant,normhist,sign
from reflection import fixed

def visual(x,width):
    z=x@ortho(x.shape[-1],width)
    q=z/np.abs(z).sum(axis=-1,keepdims=True)
    g=sign(z[:,IDX].mean(axis=2))
    return np.stack([np.roll(q,-d//5,axis=1).transpose(1,0,2)@g.transpose(1,2,0) for d in PROBES])

def distribution(pix,texture=False):
    def feature(im):
        vals=local_binary_pattern(im,14,2,method='uniform') if texture else im
        h=np.histogram(vals[im>10],16,range=(0,16 if texture else 256))[0]
        return h/h.sum()
    x=np.array([[feature(im) for im in row] for row in pix])
    g=normhist(quant(x[:,IDX].mean(2)))
    q=normhist(x)
    return np.stack([1-np.sqrt((1-np.roll(q,-d//5,axis=1).transpose(1,0,2)@g.transpose(1,2,0)).clip(0)) for d in PROBES])

def threshold(scores):
    a,b=np.array(list(combinations(range(14),2))).T
    c=np.array([[i for i in range(14) if i not in pair] for pair in zip(a,b)]).T
    return np.quantile(np.maximum(scores[:8,:,c,a],scores[:8,:,c,b]),.995)

def cases():
    x=np.load('features/texture.npy')
    raw=np.concatenate([np.load('features/ext.npz')['features'][::5],np.load('coil-cls.npy')])
    pix=images()
    colors=distribution(pix)
    main=visual(x[:,:,0],256)
    mirror=visual(x[:,:,0],384)
    yield 'mean',.5*main+.25*visual(x[:,:,1],128)+.25*colors
    yield 'sd',.55*main+.20*visual(x[:,:,2],128)+.25*colors
    yield 'raw',.75*visual(raw,384)+.25*colors
    yield 'mirror',.75*mirror+.25*colors
    yield 'lbp',.75*mirror+.25*distribution(pix,True)

if __name__=='__main__':
    rows=[]
    for name,s in cases():
        t=threshold(s)
        rows+=list(fixed(name,s[:, :,14:,14:],t))
        if name=='mean':
            bad=(s[:,:,14:,14:]>t).sum(axis=(0,1))
            np.fill_diagonal(bad,0)
            np.savetxt('texture-pairs.csv',bad,delimiter=',',fmt='%d')
    save('texture.csv',rows)
