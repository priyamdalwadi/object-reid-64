"""Class conditional likelihoods on existing 64-byte comparison channels."""
from functools import partial
from sklearn.preprocessing import StandardScaler
from physical_bits import main,np,threadpool_limits
from angle_fit import balanced
from physical_transfer import MASK


def fit(data,mode):
    x,y,w=balanced(data,None)
    scaler=StandardScaler().fit(x,sample_weight=w)
    z=scaler.transform(x)
    means=[]
    cov=[]
    for label in [False,True]:
        take=y==label
        weight=w[take]/w[take].sum()
        mu=weight@z[take]
        a=z[take]-mu
        means.append(mu)
        cov.append((a.T*weight)@a)
    pool=np.mean(cov,axis=0)
    chol=[]
    for c in cov:
        matrix=dict(lda=pool,qda=c,diag=np.diag(c.diagonal()),rda=.5*(c+pool))[mode]
        chol.append(np.linalg.cholesky(matrix+.1*np.eye(len(c))))

    def score(pair):
        raw,valid=pair
        points=scaler.transform(raw.reshape(-1,len(pool)))
        ll=[]
        for center,L in zip(means,chol):
            delta=np.linalg.solve(L,(points-center).T)
            ll.append(-np.log(L.diagonal()).sum()-.5*(delta**2).sum(0))
        s=(ll[1]-ll[0]).reshape(valid.shape)
        assert np.isfinite(s).all() and np.all(abs(s)<1e5)
        return np.where(valid,s,MASK)
    return score


if __name__=='__main__':
    with threadpool_limits(1):
        models={'full':None}
        models.update({k:partial(fit,mode=k) for k in ['lda','qda','diag','rda']})
        main(models,'physical-lda.csv')
