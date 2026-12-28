"""From CameraLab/abo. Deterministic candidate selection without scores."""
from collections import defaultdict
import glob,gzip,hashlib,csv,json
from pathlib import Path
import concurrent.futures as cf
import requests,cv2,numpy as np


def sha(k):
    return hashlib.sha256(k.encode()).hexdigest()


def candidates():
    keys=defaultdict(set)
    for p in sorted(glob.glob('listings/metadata/*gz')):
        for line in gzip.open(p):
            if b'spin_id' not in line:
                continue
            d=json.loads(line)
            if d['product_type'][0]['value']!='CHAIR':
                continue
            k=d['spin_id']
            v=keys[k]
            v.add('item-'+d['item_id'])
            for column in ['model_number','model_name']:
                for a in d.get(column,[]):
                    s=str(a.get('value','')).strip().lower()
                    if s:
                        v.add(column+'-'+s)
            v.update('img-'+i for i in [d.get('main_image_id')]+d.get('other_image_id',[]) if i)
    parent={k:k for k in keys}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    lookup={}
    for k,v in keys.items():
        for val in sorted(v):
            parent[root(k)]=root(lookup.setdefault(val,k))
    old={r['spin'] for r in csv.DictReader(open('views.csv',encoding='utf8'))}
    old.update(k for ds,k,_ in json.load(open('aux-list.json')) if ds=='chairs')
    assert len(old)==166
    used={root(k) for k in old}
    for k in sorted(keys,key=sha):
        if root(k) in used or not any(v.startswith('model_number-') for v in keys[k]):
            continue
        used.add(root(k))
        yield k


def download(job):
    k,i=job
    name=f'{k}_{i:02d}.jpg'
    path=Path('reserve')/name
    url=f'https://amazon-berkeley-objects.s3.amazonaws.com/spins/original/{k[:2]}/{k}/{name}'
    for attempt in range(3):
        try:
            if path.exists():
                raw=path.read_bytes()
            else:
                r=requests.get(url,timeout=30)
                r.raise_for_status()
                raw=r.content
            assert cv2.imdecode(np.frombuffer(raw,np.uint8),1) is not None
            if not path.exists():
                path.write_bytes(raw)
            return k,i*5,path.as_posix(),hashlib.sha256(raw).hexdigest(),url
        except (AssertionError,requests.RequestException):
            continue


if __name__=='__main__':
    pool=list(candidates())
    print(len(pool),'candidate families',flush=True)
    assert 366<=len(pool)<=510
    Path('reserve').mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(10) as e,open('reserve.csv','w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['spin','degrees','file','sha256','url'])
        for j,row in enumerate(e.map(download,[(k,i) for k in pool for i in (0,18,54)])):
            if row:
                writer.writerow(row)
            if (j+1)%300==0:
                print(j+1,flush=True)
