import warnings,csv
import distribution as new
import distribution_first as old
from distribution import np,ROOT,threadpool_limits
from quarter_final import BASE


def decisions(mats,t,g,h):
    a=np.vstack([x for m in mats for x in m])
    second,top=np.sort(a,axis=1)[:,-2:].T
    return np.concatenate([(a>=(max(t,g) if h==0 else t)).ravel(),
        np.where((top>second)&(top>=t)&(top+h*(top-second)>=g),a.argmax(1),-1)])


def verify(data,audit,mode):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='invalid value encountered in sqrt',category=RuntimeWarning)
        original=list(old.split(data))
    for (c,a,b),(k,x,y) in zip(original,split(data,audit,mode),strict=True):
        assert c==k
        drift=max(np.max(abs(s-t)) for m,n in zip(a+b,x+y) for s,t in zip(m,n))
        for h in (0,.5):
            g0=old.gates(a,h)
            g1=new.gates(x,h)
            changes=int(np.count_nonzero(decisions(b,*g0,h)!=decisions(y,*g1,h)))
            checks.append(dict(mode=mode,category=c,h=h,max_score_delta=drift,
                               max_cut_delta=max(abs(np.subtract(g0,g1))),changes=changes))
        yield k,x,y


if __name__=='__main__':
    split=new.split
    new.split=verify
    checks=[]
    with threadpool_limits(1):
        new.run()
    new.save(ROOT/'distribution-parity.csv',checks)
    before=list(csv.DictReader((BASE/'distribution-first.csv').open()))
    after=list(csv.DictReader((ROOT/'distribution.csv').open()))
    for a,b in zip(before,after,strict=True):
        assert all(a[k]==b[k] for k in a if k not in ('t','g'))
    print('decision changes',sum(r['changes'] for r in checks))
    print('largest score and cutoff drift',max(r['max_score_delta'] for r in checks),max(r['max_cut_delta'] for r in checks))
