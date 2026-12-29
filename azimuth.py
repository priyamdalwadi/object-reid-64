"""Paired orientation sensitivity on the unchanged extra development identities."""
from fixed_transfer import (table,read,subset,datasets,NEW,np,save,ROOT,csv,
                            StandardScaler,scores,evaluate,threadpool_limits)
from look_data import features
from opposite_extract import extract,Path,digest,cv2


def images():
    old=[r for r in table('final-eligible') if r['role']!='ref']
    with Path('abo/azimuth-manifest.csv').open() as f:
        fresh=list(csv.DictReader(f))
    assert len(old)==len(fresh)==1548
    owner={}
    audit=[]
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite','final-eligible']:
        for r in table(name):
            assert owner.setdefault(r['sha256'],r['spin'])==r['spin']
    for phase,batch in enumerate([old,fresh]):
        for i,r in enumerate(batch):
            k=old[i]['spin']
            deg=90*(i%4)+45*phase
            assert k==r['spin'] and int(r['degrees'])==deg
            assert r['file']==f'reserve/{k}_{deg//5:02d}.jpg'
            p=Path('abo')/r['file']
            assert digest(p)==r['sha256']
            repeat=bool(phase and r['sha256'] in owner)
            assert owner.setdefault(r['sha256'],k)==k
            h,w=cv2.imread(str(p)).shape[:2]
            audit.append(dict(category=old[i]['category'],spin=k,degrees=deg,
                              width=w,height=h,repeat=int(repeat),sha256=r['sha256']))
    save(ROOT/'azimuth-images.csv',audit)
    print('verified',len(audit),'images, repeated',sum(r['repeat'] for r in audit),flush=True)
    extract(fresh,'azimuth',allow_same_spin=True)
    return old,read('azimuth')


def main():
    train,_,_,_,inputs=features(True)
    scale=StandardScaler().fit(train.reshape(-1,15))
    model,=[r for r in table('lookalikes-fit') if r['arm']=='smooth']
    w=np.array([float(model['w'+str(i)]) for i in range(16)])
    t,h=.08585870779414241,6.663939191081735
    panels={cat:d for i,cat,_,d,_ in datasets() if i>=6}
    prior=[r for r in table('fixed-transfer') if r['group']=='extra' and r['arm']=='smooth']
    assert len(prior)==8
    out=[]
    ids=[]
    def run(cat,start,data,spins):
        n=len(spins)
        assert n==NEW[cat]+22 and len(data['lab'])==4*n
        ix=(np.arange(4)+start//90)%4
        assert np.array_equal((ix*90+start%90)%360,(start+np.arange(4)*90)%360)
        x=inputs(subset(data,(np.arange(n)[:,None]*4+ix).ravel()))
        z=np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])@w
        s,m,c,right,probe=scores(z,0)
        accepted=(s.max(2)>=t)&(c>=h)
        hit=accepted[:,:44]&right
        err=accepted[:,44:]
        for row in evaluate(z,t,h):
            if start==0:
                ref,=[r for r in prior if r['category']==cat and r['scope']==row['scope']]
                assert float(ref['t'])==t and float(ref['h'])==h
                assert all(str(v)==ref[k] for k,v in row.items())
            out.append(dict(category=cat,start=start,**row))
        def count(where,values):
            return np.bincount(where[values],minlength=n)
        plus=count(probe[:,:44:2],hit[:,::2])
        minus=count(probe[:,1:44:2],hit[:,1::2])
        unknown=count(probe[:,44:],err)
        assert plus.sum()==row['plus'] and minus.sum()==row['minus'] and unknown.sum()==row['unknown']
        assert max(plus.max(),minus.max())<=22 and unknown.max()<=2*(n-22)
        for j,k in enumerate(spins):
            ids.append(dict(category=cat,start=start,spin=k,plus=plus[j],minus=minus[j],
                            unknown=unknown[j],absent=2*(n-22)))
    names={cat:[r['spin'] for r in table('final-eligible') if r['role']!='ref'
                and r['category']==cat and r['degrees']=='0'] for cat in NEW}
    for cat,d in panels.items():
        run(cat,0,d,names[cat])
    print('Original parity verified',flush=True)
    old,fresh=images()
    for cat,d in panels.items():
        ix=np.array([j for j,r in enumerate(old) if r['category']==cat])
        assert [old[j]['spin'] for j in ix[::4]]==names[cat]
        for angle in (90,45,135):
            run(cat,angle,d if angle==90 else subset(fresh,ix),names[cat])
    assert len(out)==32 and len(ids)==1548
    save(ROOT/'azimuth.csv',out)
    save(ROOT/'azimuth-ids.csv',ids)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
