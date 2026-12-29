"""From CameraLab. No scores or neural features."""
import family_pool as f
from family_pool import ROOT,BASE,csv,gzip,json,re,sha,cv2,ThreadPoolExecutor,fingerprint,Counter
from pathlib import Path

CATS=['RUG','VASE','DRESSER','OTTOMAN','PHOTO_FRAME','MIRROR']
FOLD={c:i%2 for i,c in enumerate(sorted(CATS,key=lambda c:sha(('blend-v1/'+c).encode())))}
OUT=ROOT/'blend-new'


def candidates():
    f.OUT=OUT
    f.CATS=CATS[:4]+['HOME','HOME_FURNITURE_AND_DECOR']
    seen=set()
    for path in ROOT.rglob('*.csv'):
        if OUT in path.parents:
            continue
        with path.open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                seen.update(v for v in [row.get('spin'),row.get('spin_id')] if v)
    paths,pool=f.pool('blend-manifest.csv',seen)
    need=set(pool['HOME']+pool['HOME_FURNITURE_AND_DECOR'])
    for path in sorted((ROOT/'listings/metadata').glob('*.gz')):
        for line in gzip.open(path):
            if b'spin_id' not in line:
                continue
            d=json.loads(line)
            k=d['spin_id']
            if k not in need:
                continue
            need.remove(k)
            words=set(re.findall('[a-z]+',' '.join(e['value'] for e in d.get('item_name',[])
                                                  if e.get('language_tag')=='en_US').lower()))
            if 'photo' in words and words&{'frame','frames'}:
                pool['PHOTO_FRAME'].append(k)
            elif 'mirror' in words and 'photo' not in words:
                pool['MIRROR'].append(k)
    assert not need
    for c in CATS:
        pool[c].sort(key=lambda k:sha(k.encode()))
    return paths,pool


if __name__=='__main__':
    cv2.setNumThreads(1)
    paths,pool=candidates()
    OUT.mkdir(exist_ok=True)
    rows=[]
    with ThreadPoolExecutor(8) as workers:
        marks=list(workers.map(fingerprint,paths))
        exact={sha(p.read_bytes()) for p in paths}
        for cat in CATS:
            counts=Counter()
            for i in range(0,len(pool[cat]),4):
                batch=pool[cat][i:i+4]
                records=list(workers.map(f.fetch,[(k,j) for k in batch for j in range(0,72,9)]))
                for j,k in enumerate(batch):
                    items=records[j*8:j*8+8]
                    if not all(items):
                        counts['missing']+=1
                        continue
                    hashes={r['sha256'] for r in items}
                    if exact&hashes:
                        counts['exact']+=1
                        continue
                    exact.update(hashes)
                    near=any((a^b).bit_count()<=4 for a in
                             (fingerprint(ROOT/r['file']) for r in items) for b in marks)
                    counts['near']+=near
                    rows.extend(dict(category=cat,fold=FOLD[cat],near=int(near),**r) for r in items)
                    counts['selected']+=1
                    if counts['selected']==40:
                        break
                if counts['selected']==40:
                    break
            print(cat,FOLD[cat],len(pool[cat]),counts,flush=True)
    with (OUT/'blend-manifest.csv').open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
