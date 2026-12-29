"""Compare the same top choice with its nearest and average alternatives."""
from winner_trust import (np,BASE,ROOT,csv,setup,gate,evaluate,confidence,save,threadpool_limits)


def select(x,y,indices):
    predict=confidence(x[:,indices],y,len(indices))
    return lambda d:predict(d[:,:,indices])


def main():
    x,y,t,cal,test=setup(extra=True)
    assert x.shape==(19200,49)
    models=[('original',confidence(x,y,0)),('winner',confidence(x,y,19)),
            ('runner',confidence(x,y,34)),('mean',select(x,y,np.r_[0:19,34:49])),
            ('both',confidence(x,y,49))]
    rows=evaluate(models,t,cal,test)
    prior={(r['arm'],int(r['panel']),r['scope']):r for r in csv.DictReader(
           (BASE/'winner-trust.csv').open())}
    saved={}
    for name,f in models:
        h=gate(cal,f)
        for i,(_,d,truth,ids) in enumerate(test):
            accepted=(d[:,:,0]>=t)&(d[:,:,1]>0)&(f(d)>=h)
            saved[name,i]=accepted&truth,accepted[:,44:],ids[:,44:]
    for row in rows:
        name,i,scope=row['arm'],row['panel'],row['scope']
        if name in ('original','winner'):
            old=prior[name,i,scope]
            assert all(int(old[k])==v for k,v in row.items() if k not in ('scope','arm','h'))
        n=1 if scope=='first' else 42
        a,b,ids=saved[name,i]
        ref,base,_=saved['winner',i]
        new=set(ids[:n][b[:n]])
        before=set(ids[:n][base[:n]])
        assert a[:n].sum()==row['correct'] and len(new)==row['ever']
        row.update(winner_gain=(a&~ref)[:n].sum(),winner_loss=(ref&~a)[:n].sum(),
                   new_ids=len(new-before),removed_ids=len(before-new))
    save(ROOT/'relative-winner.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
