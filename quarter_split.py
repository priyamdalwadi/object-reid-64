"""Create deterministic ABO family panels without scoring. Run from CameraLab/abo."""
import csv,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import cv2
from quarter_pool import candidates,sha


def fingerprint(path):
    a=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    b=cv2.resize(a,(17,16),interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(b[:,1:]>b[:,:-1]).tobytes(),'big')


def select():
    base=[r['file'] for r in csv.DictReader(open('views.csv',encoding='utf8'))]
    base.extend(r['file'] for r in csv.DictReader(open('aux-all.csv')) if r['dataset']=='chairs')
    marks=[fingerprint(p) for p in base]
    pool=defaultdict(list)
    for r in csv.DictReader(open('reserve.csv')):
        pool[r['spin']].append(r)
    kept=[]
    skipped=Counter()
    for k in candidates():
        rows=pool[k]
        if [r['degrees'] for r in rows]!=['0','90','270']:
            skipped['missing']+=1
            continue
        assert all(hashlib.sha256(Path(r['file']).read_bytes()).hexdigest()==r['sha256'] for r in rows)
        new=[fingerprint(r['file']) for r in rows]
        if any((a^b).bit_count()<=4 for a in new for b in marks):
            skipped['dup']+=1
            continue
        kept.append(k)
        marks.extend(new)
    print('eligible',len(kept),skipped)
    assert len(kept)>=454
    for split,keys in [('cal',kept[:88]),('known',kept[88:154]),('absent',kept[154:454])]:
        with open('quarter-'+split+'.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['panel','direction',*rows[0]],lineterminator='\n')
            writer.writeheader()
            for i,k in enumerate(keys):
                n=100 if split=='absent' else 22
                for r in pool[k]:
                    writer.writerow(dict(panel=i//n,direction=90 if i%2==0 else 270,**r))


if __name__=='__main__':
    select()
