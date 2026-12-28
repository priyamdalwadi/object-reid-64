"""Score only serialized galleries and query inputs against locked shared state."""
from quarter_final import ROOT,BASE,read,digest,save,compare,threadpool_limits
from opposite import project,result
from final_eligible import CATS
import numpy as np
import csv,json


def run():
    lock=next(csv.DictReader((BASE/'final-lock.csv').open()))
    assert digest(ROOT/'log-base.npz')==lock['base']
    assert digest(ROOT/'final-fit.npz')==lock['sha']
    hashes=json.loads((BASE/'final-hashes.json').read_text())
    for name,h in hashes.items():
        assert digest(ROOT/name)==h
    t,g,h=map(float,[lock['raw'],lock['winner'],lock['h']])
    assert h==.5 and lock['mode']=='mad'
    model=read('final-fit')
    rows=[]
    mats=[]
    for cat,n in CATS.items():
        m=read('log-base')
        domain=read(cat+'-domain')
        m.update(domain)
        blob=(ROOT/(cat+'.bin')).read_bytes()
        probes=read(cat+'-probes')
        assert len(blob)==1408 and len(probes['low'])==44+n
        def score(b):
            x=compare(m,b,probes)[1]
            return (project(x,model)-m['u'])/m['v']
        s=score(blob)
        assert np.isfinite(s).all() and m['v']>=1
        rev=np.frombuffer(blob,'u1').reshape(-1,64)[::-1].tobytes()
        np.testing.assert_allclose(score(rev),s[:,::-1],rtol=0,atol=1e-10)
        trial=(s[:44],s[44:])
        mats.append(trial)
        r=result([trial],h,t,g)
        top=np.sort(s,axis=1)[:,-2:]
        a,b=top.T
        accept=(b>a)&(b>=t)&(b+.5*(b-a)>=g)
        truth=np.arange(44)//2
        assert r['correct']==sum(accept[:44]&(s[:44].argmax(1)==truth))
        assert r['unknown']==sum(accept[44:])
        assert r['false_pairs']==(s>=t).sum()-(s[np.arange(44),truth]>=t).sum()
        print(cat,r)
        rows.append(dict(category=cat,**r))
    r=result(mats,h,t,g)
    assert (r['known'],r['absent'],r['pairs'])==(176,299,10274)
    print('pooled',r)
    rows.append(dict(category='pooled',**r))
    save(ROOT/'final-results.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
