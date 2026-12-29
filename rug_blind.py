"""From CameraLab after rug_planar. Checks before accessing blind frames."""
from rug_planar import load,evaluate,ROOT,report,np,save,threadpool_limits
from rug_features import encode,digest,Path,BASE,HASH
import csv

MODELS=[
    ('box','3cbc7d03350f003f42d94fae59d4f4270014cfd40c378d774ec35bf70156bfed',2.4111027166962833,3.0863159719926396),
    ('quad','fce6027de543dba7e5ace2003791318c11f4e5543a11b18bf8e6e0624ff052ef',1.513621042651235,2.5858684916229313)]


def verify():
    assert digest(Path('models/dinov2-base/model.safetensors'))==HASH
    assert digest(Path('models/siglip2/model.safetensors'))=='612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b'
    with (BASE/'rug-planar.csv').open() as f:
        prior=list(csv.DictReader(f))
    models=[]
    for i,(name,expected,t,h) in enumerate(MODELS):
        path=ROOT/('rug-'+name+'-frozen.npz')
        assert digest(path)==expected
        with np.load(path) as z:
            model=dict(z)
        assert tuple(model['gates'])==(t,h)
        rows=report(name,'cal',evaluate(load('cal',i),model),(t,h))
        assert [{k:str(v) for k,v in row.items()} for row in rows]==[
            row for row in prior if row['method']==name and row['role']=='cal']
        models.append(model)
    return models


def test(models):
    rows,paired=[],[]
    for i,model in enumerate(models):
        name,_,t,h=MODELS[i]
        blocks=evaluate(load('blind',i),model)
        rows.extend(report(name,'blind',blocks,(t,h)))
        current=[]
        for j,(s,m,c,right,probe) in enumerate(blocks):
            assert len(s)==57
            ok=(s.max(2)>=t)&(c>=h)&np.isfinite(c)
            hit=ok[:,:44]&right
            err=ok[:,44:]
            current.append((hit,err))
            if i:
                a,b=control[j]
                for scope,n in [('first',1),('all',57)]:
                    paired.append(dict(scope=scope,start=45*j,gained=(hit&~a)[:n].sum(),
                                  lost=(a&~hit)[:n].sum(),added=(err&~b)[:n].sum(),
                                  prevented=(b&~err)[:n].sum()))
        control=current
    save(ROOT/'rug-blind.csv',rows)
    save(ROOT/'rug-blind-paired.csv',paired)


if __name__=='__main__':
    with threadpool_limits(1):
        frozen=verify()
        encode(['blind'])
        test(frozen)
