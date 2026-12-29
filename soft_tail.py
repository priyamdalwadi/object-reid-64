"""Nonlinear match features using unchanged fit-only scaling and 64-byte records."""
from width_weight import study,np,train,samples,optimize,threadpool_limits
from query_warp import masked


def fit_arm(data,flag,eligible,arg,log):
    family,a=arg
    base=train(data)
    scale=base[2]
    def soften(z):
        if family=='asinh':
            return np.arcsinh(a*z)/a
        return np.sign(z)*np.log1p(a*np.abs(z))/a
    groups=samples(data,scale)
    for pos,(x,w,q,g) in groups.items():
        if pos:
            w=1/np.bincount(q)[q]
            w=w/w.sum()
        if a:
            # Both functions are odd, preserving the folded label sign.
            x[:,:-1]=soften(x[:,:-1])
        groups[pos]=x,w,q,g
    model=optimize(groups,base,{False:.05,True:.30},log,by_id=True)
    def predict(head,pair):
        x,ok=pair
        z=(x-scale.mean_)/scale.scale_
        v=soften(z)*scale.scale_+scale.mean_
        assert np.isfinite(v[ok]).all()
        return masked(head,(v,ok))
    return model,dict(predict=predict) if a else {}


if __name__=='__main__':
    arms={'original':('identity',0)}
    arms.update({f+str(a):(f,a) for f in ('asinh','log') for a in (.5,1,2)})
    with threadpool_limits(1):
        study(arms,fit_arm,'soft-tail')
