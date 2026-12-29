"""Run from CameraLab after expected_view."""
from expected_view import (run,table,read,datasets,rotate,truth,np,scores,evaluate,
                           save,ROOT,threadpool_limits,Path,hashlib)
from final_pack import check
import csv


def main():
    records=[r for r in check() if r['role']=='ref']
    assert len(records)==192
    owner={}
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite','azimuth-images']:
        for r in table(name):
            owner[r['sha256']]=r['spin']
    for r in records:
        assert r['sha256'] not in owner
        assert hashlib.sha256((Path('abo')/r['file']).read_bytes()).hexdigest()==r['sha256']
    refs={cat:r for i,cat,r,_,_ in datasets() if i>=6}
    assert len(refs)==4 and all(len(v['lab'])==48 for v in refs.values())
    prior=table('expected-view')
    rows,logs=[],[]
    def observe(arm,panels,t,h,mean,score):
        if arm.endswith('_half'):
            return
        with (ROOT/'fixed-coverage.csv').open() as f:
            coverage=list(csv.DictReader(f))
        assert len(coverage)==8 and all(r['single']==r['n'] for r in coverage)
        for cat,d in refs.items():
            errors=np.stack([truth(score(rotate(d,a)))-mean for a in [0,90]])
            assert errors.shape==(2,12)
            per_id=errors.mean(0)
            offset=per_id.mean()
            logs.append(dict(arm=arm,category=cat,mean=mean,offset=offset,sd=per_id.std(ddof=1),
                minimum=per_id.min(),maximum=per_id.max(),zero=errors[0].mean(),ninety=errors[1].mean()))
            for a in [0,45,90,135]:
                z=panels['extra',cat,a]
                s,_,c,right,_=scores(z,0)
                order=np.argsort(s,axis=2,kind='stable')
                for strength in [0,.5,1]:
                    shift=strength*offset
                    result=z-shift
                    v,_,confidence,correct,_=scores(result,0)
                    assert np.array_equal(order,np.argsort(v,axis=2,kind='stable'))
                    assert np.array_equal(right,correct)
                    assert np.array_equal(np.isfinite(c),np.isfinite(confidence))
                    assert np.allclose(c-shift,confidence,rtol=0,atol=1e-12)
                    assert np.allclose(np.diff(np.sort(v,axis=2)[:,:,-2:]),
                                       np.diff(np.sort(s,axis=2)[:,:,-2:]),rtol=0,atol=1e-12)
                    for row in evaluate(result,t,h):
                        if not strength:
                            ref,=[r for r in prior if r['category']==cat and r['arm']==arm and
                                  int(r['start'])==a and r['scope']==row['scope']]
                            assert t==float(ref['t']) and h==float(ref['h'])
                            assert all(str(val)==ref[k] for k,val in row.items())
                        rows.append(dict(arm=arm,category=cat,start=a,strength=strength,shift=shift,
                             mean_error=truth(result).mean()-mean,**row))
    run(observe)
    assert len(rows)==384 and len(logs)==16
    save(ROOT/'reference-bias.csv',rows)
    save(ROOT/'reference-offset.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
