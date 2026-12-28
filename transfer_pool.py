"""Prepare a prospective sample from ABO. No feature extraction or scoring."""
from collections import defaultdict,Counter
import glob,gzip,hashlib,csv,json
from pathlib import Path
import concurrent.futures as cf
from quarter_pool import download,sha
from quarter_split import fingerprint

CATS=['TABLE','SOFA','LAMP']


def groups():
    keys=defaultdict(set)
    cats=defaultdict(set)
    for p in sorted(glob.glob('listings/metadata/*gz')):
        for line in gzip.open(p):
            if b'spin_id' not in line:
                continue
            d=json.loads(line)
            k=d['spin_id']
            cats[k].add(d['product_type'][0]['value'])
            v=keys[k]
            v.add('item-'+d['item_id'])
            for field in ['model_number','model_name']:
                for a in d.get(field,[]):
                    s=str(a.get('value','')).strip().lower()
                    if s:
                        v.add(field+'-'+s)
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
    families=defaultdict(set)
    for k in keys:
        families[root(k)].update(cats[k])
    used=set()
    pool=defaultdict(list)
    for k in sorted(keys,key=sha):
        if root(k) in used or not any(v.startswith('model_number-') for v in keys[k]):
            continue
        cat=families[root(k)]
        if len(cat)!=1 or next(iter(cat)) not in CATS:
            continue
        pool[next(iter(cat))].append(k)
        used.add(root(k))
    return pool


def prepare():
    pool=groups()
    print({k:len(v) for k,v in pool.items()},flush=True)
    earlier=[]
    for f in ['views.csv','sneakers.csv','aux-all.csv','reserve.csv']:
        earlier.extend(r['file'] for r in csv.DictReader(open(f,encoding='utf8')))
    with cf.ThreadPoolExecutor(8) as workers:
        marks=list(workers.map(fingerprint,earlier))
        print(len(marks),'prior images',flush=True)
        with open('transfer-sample.csv','w',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['category','role','direction','spin','degrees','file','sha256','url'])
            for cat in CATS:
                count=0
                excluded=Counter()
                for start in range(0,len(pool[cat]),24):
                    jobs=[(k,i) for k in pool[cat][start:start+24] for i in (0,18,54)]
                    results=list(workers.map(download,jobs))
                    for offset in range(0,len(results),3):
                        batch=results[offset:offset+3]
                        if not all(batch):
                            excluded['missing']+=1
                            continue
                        new=[fingerprint(row[2]) for row in batch]
                        if any((a^b).bit_count()<=4 for a in new for b in marks):
                            excluded['duplicate']+=1
                            continue
                        marks.extend(new)
                        for r in batch:
                            writer.writerow([cat,'known' if count<22 else 'absent',90 if count%2==0 else 270,*r])
                        count+=1
                        if count==122:
                            break
                    print(cat,count,excluded,flush=True)
                    f.flush()
                    if count==122:
                        break


if __name__=='__main__':
    prepare()
