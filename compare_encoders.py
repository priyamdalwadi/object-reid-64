import numpy as np
from texture import images,distribution,threshold,visual
from reflection import fixed
from asymmetric import save

def cases():
    raw=np.concatenate([np.load('features/ext.npz')['features'][::5],np.load('coil-cls.npy')])
    h=distribution(images())
    base=.5*visual(raw,256)+.25*h
    res=np.load('features/resnet.npy')
    yield 'resnet',base+.25*visual(res[:,:,:2048],128)
    yield 'logits',base+.25*visual(res[:,:,2048:],128)
    for name in ['siglip2','clip']:
        x=np.load('features/'+name+'.npy')
        yield name,.75*visual(x,384)+.25*h
        yield name+'-blend',base+.25*visual(x,128)

if __name__=='__main__':
    save('encoders.csv',[row for name,s in cases() for row in fixed(name,s[:,:,14:,14:],threshold(s))])
