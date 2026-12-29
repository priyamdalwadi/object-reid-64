"""Run from CameraLab. Construct frozen product holdout without scoring."""
import csv,gzip,json,hashlib,re,time,sys
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import requests,cv2,numpy as np
from quarter_split import fingerprint

CATS=['TABLE','OTTOMAN','SHELF','DESK']
BASE=Path(__file__).parent
ROOT=Path('abo')
OUT=ROOT/'family-new'
sha=lambda x:hashlib.sha256(x).hexdigest()


def pool(manifest='family-manifest.csv',extra_seen=()):
    parent={}
    labels={}
    cats=defaultdict(set)
    valid=set()
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for path in sorted((ROOT/'listings/metadata').glob('*.gz')):
        for line in gzip.open(path):
            if b'spin_id' not in line:
                continue
            d=json.loads(line)
            k=d['spin_id']
            parent.setdefault(k,k)
            cats[k].add(d['product_type'][0]['value'])
            keys=[('id',d['item_id'])]
            for field in ('model_number','model_name'):
                for entry in d.get(field,[]):
                    v=str(entry.get('value','')).strip().lower()
                    if v:
                        keys.append((field,v))
                        if field=='model_number' and v not in {'none','null','n/a','unknown','generic','na','0','-'}:
                            valid.add(k)
            keys.extend(('photo',x) for x in [d.get('main_image_id')]+d.get('other_image_id',[]) if x)
            for v in keys:
                parent[root(k)]=root(labels.setdefault(v,k))
    paths=sorted(p for p in ROOT.rglob('*.jpg') if OUT not in p.parents)
    seen={p.stem.split('_')[0] for p in paths}
    for p in [*ROOT.glob('*.csv'),*BASE.glob('*.csv')]:
        if p.name==manifest:
            continue
        with p.open(encoding='utf-8-sig') as f:
            table=csv.DictReader(f)
            if 'spin' in (table.fieldnames or []):
                seen.update(r['spin'] for r in table)
    seen.update(extra_seen)
    used={root(k) for k in seen if k in parent}
    families=defaultdict(set)
    for k in parent:
        families[root(k)].update(cats[k])
    result=defaultdict(list)
    for k in sorted(valid,key=lambda a:sha(a.encode())):
        family=root(k)
        if family in used or len(families[family])!=1:
            continue
        c=next(iter(cats[k]))
        if c in CATS:
            used.add(family)
            result[c].append(k)
    print('pool',len(paths),[(c,len(result[c])) for c in CATS],flush=True)
    return paths,result


def fetch(pair):
    k,j=pair
    assert re.fullmatch('[0-9a-f]{8}',k)
    name=f'{k}_{j:02d}.jpg'
    path=OUT/name
    url=f'https://amazon-berkeley-objects.s3.amazonaws.com/spins/original/{k[:2]}/{k}/{name}'
    for attempt in range(3):
        try:
            if path.exists():
                raw=path.read_bytes()
            else:
                r=requests.get(url,timeout=25)
                if r.status_code==404:
                    return None
                r.raise_for_status()
                raw=r.content
            if cv2.imdecode(np.frombuffer(raw,np.uint8),1) is None:
                return None
            if not path.exists():
                path.write_bytes(raw)
            return dict(spin=k,degrees=j*5,file=path.relative_to(ROOT).as_posix(),sha256=sha(raw),url=url)
        except requests.RequestException:
            if attempt==2:
                raise
            time.sleep(1)
    return None


def build(count=42,manifest='family-manifest.csv',strict=True):
    cv2.setNumThreads(1)
    paths,choices=pool(manifest)
    if '--check' in sys.argv:
        return
    OUT.mkdir(exist_ok=True)
    rows=[]
    with ThreadPoolExecutor(8) as threads:
        marks=list(threads.map(fingerprint,paths))
        exact={sha(p.read_bytes()) for p in paths}
        for cat in CATS:
            n=0
            reasons=Counter()
            for start in range(0,len(choices[cat]),6):
                jobs=[(k,j) for k in choices[cat][start:start+6] for j in (0,18,36,54)]
                data=list(threads.map(fetch,jobs))
                for i in range(0,len(data),4):
                    batch=data[i:i+4]
                    if not all(batch):
                        reasons['missing']+=1
                        continue
                    keys={r['sha256'] for r in batch}
                    if keys&exact:
                        reasons['exact']+=1
                        continue
                    new=[fingerprint(ROOT/r['file']) for r in batch]
                    if any((a^b).bit_count()<=4 for a in new for b in marks):
                        reasons['near']+=1
                        continue
                    marks.extend(new)
                    exact.update(keys)
                    rows.extend(dict(category=cat,**r) for r in batch)
                    n+=1
                    if n==count:
                        break
                print(cat,start,n,dict(reasons),flush=True)
                if n==count:
                    break
            if strict:
                assert n==count,cat
            print('selected',cat,n,dict(reasons),flush=True)
    if strict:
        assert len(rows)==4*count*len(CATS)
    with (OUT/manifest).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    build()
