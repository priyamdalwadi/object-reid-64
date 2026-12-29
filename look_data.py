"""Disjoint role manifest and 64-byte ABO comparison inputs."""
import csv,gzip,json,hashlib
from pathlib import Path
import numpy as np
from opposite_pool import groups,BASE
from quarter_final import read,subset,compare
from turn import pack


def audit_source(ids,extra=()):
    rows={}
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite']:
        for r in csv.DictReader((BASE/(name+'.csv')).open()):
            rows[r['spin'],int(r['degrees'])]=r
    for r in extra:
        rows[r['spin'],int(r['degrees'])]=r
    digest=set()
    for i in ids:
        for a in [0,90,180,270]:
            r=rows[i,a]
            sha=hashlib.sha256((Path('abo')/r['file']).read_bytes()).hexdigest()
            assert sha==r['sha256'] and sha not in digest
            digest.add(sha)
    assert len(digest)==4*len(ids)
    parent={}
    labels={}
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for path in sorted(Path('abo/listings/metadata').glob('*.gz')):
        for line in gzip.open(path):
            if b'spin_id' not in line:
                continue
            d=json.loads(line)
            k=d['spin_id']
            parent.setdefault(k,k)
            keys=[('id',d['item_id'])]
            for field in ('model_number','model_name'):
                for entry in d.get(field,[]):
                    v=str(entry.get('value','')).strip().lower()
                    if v:
                        keys.append((field,v))
            keys.extend(('photo',x) for x in [d.get('main_image_id')]+d.get('other_image_id',[]) if x)
            for v in keys:
                parent[root(k)]=root(labels.setdefault(v,k))
    families=[root(k) for k in ids]
    print('spins/families/files',len(ids),len(set(families)),len(digest),flush=True)
    return families


def split():
    panels=list(groups())
    ids=sum(panels,[])
    assert len(set(ids))==len(ids)==732 and all(len(p)==122 for p in panels)
    families=np.array(audit_source(ids))
    order=np.array([sorted(range(122),key=lambda j:hashlib.sha256(p[j].encode()).digest())
                    for p in panels])+122*np.arange(6)[:,None]
    original={k:r for panel in order for r,group in enumerate(np.split(panel,[40,80])) for k in group}
    assigned={}
    for f in set(families):
        members=np.flatnonzero(families==f)
        if len(members)>1:
            k=min(members,key=lambda j:hashlib.sha256(ids[j].encode()).digest())
            assigned.update({j:original[k] for j in members})
    for panel in order:
        single=iter([k for k in panel if k not in assigned])
        for r,n in enumerate((40,40,42)):
            count=n-sum(assigned.get(k)==r for k in panel)
            assert count>=0
            for _ in range(count):
                assigned[next(single)]=r
        panel[:]=sorted(panel,key=assigned.get)
    assert len(assigned)==732
    assert all(len({assigned[k] for k in np.flatnonzero(families==f)})==1 for f in set(families))
    for r,a in enumerate(np.split(order,[40,80],axis=1)):
        assert all(assigned[k]==r for k in a.ravel())
        print(r,'families',len(set(families[a].ravel())),flush=True)
    print('changed roles',sum(original[k]!=v for k,v in assigned.items()),flush=True)
    assert sorted(order.ravel())==list(range(732))
    digest=hashlib.sha256(' '.join(ids[k] for k in order.ravel()).encode()).hexdigest()
    print(digest,flush=True)
    return order,families[order],digest


def features(with_encoder=False,with_groups=False):
    order,families,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    data=read('opposite')
    assert all(len(data[k])==2928 for k in ('low','sig','lab'))
    def fetch(idx):
        return subset(data,(idx.reshape(-1,1)*4+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    inputs=encoder(train)
    result=inputs(train),[inputs(fetch(p[40:80])) for p in order],[inputs(fetch(p[80:])) for p in order],families
    if with_groups:
        return *result,lambda ix: inputs(fetch(ix)),order
    return (*result,inputs) if with_encoder else result


def encoder(train):
    m=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for k,w in [('low',256),('sig',128)]:
        x=train[k]
        m[k+'_mean']=x.mean(0)
        m[k+'_proj']=np.random.default_rng(2026).normal(size=(x.shape[1],w)).astype('f')
    def inputs(d):
        blob=pack(m,d,2)
        assert len(blob)==64*(len(d['lab'])//4)
        q=subset(d,slice(1,None,2))
        _,x=compare(m,blob,q)
        assert np.isfinite(x).all() and (x[:,:,-1]>0).all()
        return x
    return inputs
