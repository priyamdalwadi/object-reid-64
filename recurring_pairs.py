"""Run locally after spread_offset. Do not publish thumbnails or titles."""
from spread_offset import run,np,table,save,ROOT,threadpool_limits
from band_grad import manifest,Path,cv2,hashlib
from quarter_split import fingerprint
from collections import Counter,defaultdict
import json,gzip


def collect(fold,arm,tests):
    gate,=[r for r in table('spread-offset-audit') if r['arm']==arm and
           r['role']=='cal' and int(r['fold'])==fold]
    t,h=float(gate['t']),float(gate['h'])
    prior=table('spread-offset')
    for (cat,start),(s,m,c,right,probe) in tests.items():
        names=[r['spin'] for r in actual if r['category']==cat and r['degrees']=='0']
        names=np.array_split(sorted(names,key=lambda j:
            hashlib.sha256(('domain-v1/'+j).encode()).digest()),2)[fold]
        n=len(s)
        assert len(names)==n
        win=(np.arange(n)[:,None]+s.argmax(2))%n
        ok=(s.max(2)>=t)&(c>=h)
        hit=ok[:,:44]&right
        err=ok[:,44:]
        for scope,end in [('first',1),('all',n)]:
            r,=[r for r in prior if r['arm']==arm and int(r['fold'])==fold and
                r['category']==cat and int(r['start'])==start and r['scope']==scope]
            assert (hit[:end].sum(),err[:end].sum(),(s[:end][m[:end]]>=t).sum(),
                    (ok[:end,:44]&~right[:end]).sum())==tuple(int(r[k]) for k in
                        ['correct','unknown','false_pairs','wrong'])
        ids=(np.arange(n)[:,None]+np.arange(n))%n
        present=(ids[:,:22,None]==np.arange(n)).any(1).astype(int)
        counts=2*((1-present).T@present)
        assert counts.sum()==22*err.size
        for i,j in zip(*np.nonzero(counts)):
            opportunities[cat,names[i],names[j]]+=counts[i,j]
        for i,j in zip(*np.nonzero(err)):
            col=j+44
            a,b=names[probe[i,col]],names[win[i,col]]
            events[cat,a,b].append((start,hashes[a,(start+90+180*(col%2))%360]))


def report():
    assert sum(map(len,events.values()))==939 and set(events)<=set(opportunities)
    paths={(r['spin'],int(r['degrees'])):Path('abo')/r['file'] for r in manifest()[2928:]}
    assert len(paths)==len(hashes)==3096
    desc={}
    for key,path in paths.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[key]
        desc[key]=fingerprint(path)
    names=defaultdict(set)
    for path in Path('abo/listings/metadata').glob('*.gz'):
        for line in gzip.open(path):
            if b'spin_id' in line:
                d=json.loads(line)
                for e in d.get('item_name',[]):
                    title=' '.join(str(e.get('value','')).lower().split())
                    if title:
                        names[d['spin_id']].add(title)
    groups=defaultdict(list)
    for key,n in opportunities.items():
        cat,a,b=key
        hits=events.get(key,[])
        starts=len(set(i for i,_ in hits))
        photos=len(set(j for _,j in hits))
        role='persistent' if min(starts,photos)>=2 else 'other' if hits else 'none'
        angles=range(0,360,45)
        dist=np.array([[(desc[a,i]^desc[b,j]).bit_count() for j in angles] for i in angles])
        reuse=bool({hashes[a,i] for i in angles}&{hashes[b,i] for i in angles})
        assert len(hits)<=n
        groups[cat,role].append([len(hits),n,dist.trace()/8,dist.min(1).mean(),reuse,
                                not (names[a] and names[b]),bool(names[a]&names[b])])
    rows=[]
    for (cat,role),v in sorted(groups.items()):
        hits,n,aligned,best,reuse,missing,same=np.array(v).T
        rows.append(dict(category=cat,role=role,pairs=len(v),errors=int(hits.sum()),possible=int(n.sum()),
            median_aligned=np.median(aligned),median_nearest=np.median(best),sha_reuse=int(reuse.sum()),
            missing=int(missing.sum()),title_overlap=int(same.sum())))
    save(ROOT/'recurring-pairs.csv',rows)
    images=[]
    for category in sorted(set(k[0] for k in events)):
        _,a,b=max((k for k in events if k[0]==category),key=lambda k:(len(events[k]),k))
        def thumb(path):
            im=cv2.imread(str(path))
            h,w=im.shape[:2]
            z=144/max(h,w)
            tile=np.full((150,150,3),255,'u1')
            small=cv2.resize(im,None,fx=z,fy=z,interpolation=cv2.INTER_AREA)
            h,w=small.shape[:2]
            y,x=(150-h)//2,(150-w)//2
            tile[y:y+h,x:x+w]=small
            return tile
        images.append(np.hstack([thumb(paths[i,j]) for i in [a,b] for j in range(0,360,90)]))
    assert cv2.imwrite(str(ROOT/'recurring-local.jpg'),np.vstack(images))


if __name__=='__main__':
    actual=table('azimuth-images')
    hashes={(r['spin'],int(r['degrees'])):r['sha256'] for r in actual}
    opportunities=Counter()
    events=defaultdict(list)
    with threadpool_limits(1):
        run(collect)
    report()
