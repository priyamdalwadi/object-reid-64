"""Partial location correction with raw score references."""
from panel_norm import np,study,threadpool_limits


def center(data,log):
    i,split,x,p,q,c=data
    a,b=q.mean(1,keepdims=True),c.mean(0,keepdims=True)
    output=dict(raw=x)
    for name,v in [('panel',p.mean()),('query',a),('candidate',b),('symmetric',.5*(a+b))]:
        for weight in (.25,.5):
            z=x-weight*v
            if name in ('panel','query'):
                assert np.array_equal(np.argsort(x),np.argsort(z))
                assert np.allclose(z-z[:,[0]],x-x[:,[0]],atol=1e-12,rtol=0)
            output[f'{name}{weight}']=z
    return output


if __name__=='__main__':
    with threadpool_limits(1):
        study(center,'panel-center')
