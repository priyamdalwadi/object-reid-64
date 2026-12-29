"""Two 2-bit divisors and three 4-bit shape channels."""
import numpy as np


def divisors(codes):
    c=(codes.astype(float)-128)/127
    scale=np.sqrt(np.maximum(0,(1+c)/2)).clip(.5)
    return scale


def indices(codes,levels=None):
    scale=divisors(codes)
    if levels is not None:
        return abs(scale[:,:,None]-levels[None]).argmin(2).astype('u1')
    return np.rint(6*(scale-.5)).astype('u1')


def recover(q,levels):
    if levels is None:
        return .5+q/6
    return levels[np.arange(2),q].astype(float)


def encode_pair(codes,widths,valid,levels=None):
    q=indices(codes,levels)
    q[~valid]=0
    assert q.max()<=3 and widths.max()<=15
    words=np.column_stack([(q[:,0]<<6)|(q[:,1]<<4)|widths[:,0],(widths[:,1]<<4)|widths[:,2]])
    assert words.dtype==np.uint8 and not words[~valid].any()
    scale,d=decode_pair(words,levels)
    assert np.array_equal(d,widths) and np.array_equal(scale,recover(q,levels))
    return words


def decode_pair(words,levels=None):
    a,b=words.T
    return recover(np.column_stack([a>>6,(a>>4)&3]),levels),np.column_stack([a&15,b>>4,b&15])


def diagnostics(mode,panel,ev,r,levels=None,errors=False):
    codes=r[r.any(1),56:58]
    q=indices(codes,levels)
    x=divisors(codes)
    y=x if mode.endswith('-native') else recover(q,levels)
    for j,key in enumerate(('dino','siglip')):
        values=ev[0][:,:,j][ev[1]]
        info={}
        if errors:
            info=dict(floor=(x[:,j]==.5).sum(),mean=x[:,j].mean(),sd=x[:,j].std(),
                      mse=((x[:,j]-y[:,j])**2).mean(),
                      inverse_mse=((1/x[:,j]-1/y[:,j])**2).mean(),
                      **{f'center{k}':levels[j,k] if levels is not None else '' for k in range(4)})
        yield dict(**info,mode=mode,panel=panel,branch=key,pairs=len(values),
                   saturated=(abs(values)==1).sum(),
                   **{f'level{k}':(q[:,j]==k).sum() for k in range(4)})


if __name__=='__main__':
    from breadth import run,threadpool_limits
    with threadpool_limits(1):
        run(coarse=True)
