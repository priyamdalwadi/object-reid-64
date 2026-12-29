"""Development-only cold replay and frozen input manifests."""
import hashlib
from turn_input import development_ids,reserved_ids,np
from score_mix import main,BASE,ROOT,csv,threadpool_limits


def selection():
    pool=sorted(reserved_ids(),key=lambda x:hashlib.sha256(f'holdout-v1-{x}'.encode()).digest())
    assert len(set(pool))==578 and not set(pool)&set(development_ids())
    return sorted(pool[:420],key=lambda x:hashlib.sha256(str(x).encode()).digest())


def check():
    ids=np.loadtxt(BASE/'turn-dev.csv',delimiter=',',dtype=int).T
    assert set(ids.ravel())==set(development_ids()) and ids.shape==(3,140)
    assert not set(ids.ravel())&set(selection())
    print('selected',hashlib.sha256(np.array(selection(),'<i4').tobytes()).hexdigest())
    for name in ['physical','native-image','warp']:
        path=ROOT/(name+'.npz')
        with np.load(path) as file:
            assert np.array_equal(ids,file['ids'])
        print(name,hashlib.sha256(path.read_bytes()).hexdigest())
    with threadpool_limits(1):
        main()
    def rows(path):
        with (path/'score-mix.csv').open() as f:
            return list(csv.DictReader(f))
    a,b=rows(BASE),rows(ROOT)
    assert len(a)==60 and a==b
    print('parity',len(a))


if __name__=='__main__':
    check()
