"""Pack twelve 7-bit profile samples and three 4-bit measurements."""
import numpy as np


def expand(words):
    bits=np.unpackbits(words,axis=1)
    q=bits[:,:84].reshape(-1,12,7)@(1<<np.arange(6,-1,-1))
    d=bits[:,84:].reshape(-1,3,4)@(1<<np.arange(3,-1,-1))
    return 1+2*q,d


def compress(photo,digits,valid):
    assert photo[valid].min()>=1 and digits.max()<=15
    q=np.rint((photo.astype(float)-1)/2).astype('u1')
    bits=np.hstack([np.unpackbits(a[:,:,None],axis=2)[:,:,-n:].reshape(len(a),-1)
                    for a,n in [(q,7),(digits,4)]])
    assert bits.shape==(len(photo),96) and not bits[~valid].any()
    words=np.packbits(bits,axis=1)
    x,d=expand(words)
    assert np.array_equal(d,digits) and np.array_equal(x,1+2*q)
    assert abs(x[valid]-photo[valid]).max()<=1
    return words
