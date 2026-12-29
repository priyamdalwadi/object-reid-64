"""Two 2-bit divisors and three 4-bit shape channels."""
import numpy as np


def indices(codes):
    c=(codes.astype(float)-128)/127
    scale=np.sqrt(np.maximum(0,(1+c)/2)).clip(.5)
    return np.rint(6*(scale-.5)).astype('u1')


def encode_pair(codes,widths,valid):
    q=indices(codes)
    assert q.max()<=3 and widths.max()<=15
    words=np.column_stack([(q[:,0]<<6)|(q[:,1]<<4)|widths[:,0],(widths[:,1]<<4)|widths[:,2]])
    assert words.dtype==np.uint8 and not words[~valid].any()
    scale,d=decode_pair(words)
    assert np.array_equal(d,widths) and np.array_equal(scale,.5+q/6)
    return words


def decode_pair(words):
    a,b=words.T
    return .5+np.column_stack([a>>6,(a>>4)&3])/6,np.column_stack([a&15,b>>4,b&15])


def diagnostics(mode,panel,ev,r):
    q=indices(r[r.any(1),56:58])
    for j,key in enumerate(('dino','siglip')):
        values=ev[0][:,:,j][ev[1]]
        yield dict(mode=mode,panel=panel,branch=key,pairs=len(values),
                   saturated=(abs(values)==1).sum(),
                   **{f'level{k}':(q[:,j]==k).sum() for k in range(4)})


if __name__=='__main__':
    from breadth import run,threadpool_limits
    with threadpool_limits(1):
        run(coarse=True)
