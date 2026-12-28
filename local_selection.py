import json,gzip,glob,csv,re,hashlib
items=json.load(open('items.json'))
foot=json.load(open('footwear.json'))
test={r['spin'] for r in csv.DictReader(open('views.csv',encoding='utf8'))}|{r['main_image'] for r in csv.DictReader(open('sneakers.csv',encoding='utf8'))}
paths={r['image_id']:r['path'] for r in csv.DictReader(gzip.open('images.csv.gz','rt'))}
keys={}
for p in sorted(glob.glob('listings/metadata/*gz')):
 for line in gzip.open(p):
  if b'SHOES' not in line and b'spin_id' not in line:continue
  d=json.loads(line)
  for k in (d.get('spin_id'),d.get('main_image_id')):
   if not k:continue
   v=keys.setdefault(k,set())
   v.add('id'+d['item_id'])
   for a in d.get('model_number',[]):
    s=str(a.get('value','')).strip().lower()
    if s:v.add('model'+s)
   v.update('img'+i for i in [d.get('main_image_id')]+d.get('other_image_id',[]) if i)
seen=set().union(*(keys[k] for k in test))
out=[]
for ds,pool in [('chairs',items),('sneakers',foot)]:
 count=0
 for k in sorted(pool,key=lambda k:hashlib.sha256(k.encode()).hexdigest()):
  if k in test or k not in keys or keys[k]&seen or not any(i.startswith('model') for i in keys[k]):continue
  if ds=='chairs':
   cat,t=items[k]
   if cat!='CHAIR' or not t or 'office' in t.lower():continue
   urls=[f'spins/original/{k[:2]}/{k}/{k}_{i:02d}.jpg' for i in [0,18,36,54]]
  else:
   t,photos=foot[k]
   if not re.search('sneaker|trainer',t,re.I) or re.search(r'\bblack\b',t,re.I) or not all(i in paths for i in photos[:5]):continue
   urls=['images/small/'+paths[i] for i in photos[:5]]
  seen.update(keys[k])
  out.append([ds,k,urls])
  count+=1
  if count>=144:break
 print(ds,count)
json.dump(out,open('aux-list.json','w'))
import cv2,numpy as np
from pathlib import Path
import collections
def fingerprint(path):
    image=cv2.imread(str(path),0)
    small=cv2.resize(image,(17,16),interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(small[:,1:]>small[:,:-1]).tobytes(),'big')

models=collections.defaultdict(set)
for p in sorted(glob.glob('listings/metadata/*gz')):
 for line in gzip.open(p):
  if b'SHOES' not in line and b'spin_id' not in line:continue
  rec=json.loads(line)
  for key in [rec.get('main_image_id'),rec.get('spin_id')]:
   if not key:continue
   for a in rec.get('model_name',[]):
    name=str(a.get('value','')).lower().strip()
    if name:models[key].add(name)
families=set().union(*(models[k] for k in test))
files=collections.defaultdict(list)
for r in csv.DictReader(open('aux-all.csv')):
 files[r['key']].append(r)
old=set()
marks=[]
for f in ['views.csv','sneakers.csv']:
 for r in csv.DictReader(open(f,encoding='utf8')):
  old.add(r['sha256'])
  marks.append(fingerprint(r['file']))
counts=collections.Counter()
reasons=collections.Counter()
with open('local-training.csv','w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=['dataset','key','index','file','sha','url'],lineterminator='\n')
 writer.writeheader()
 for ds,k,urls in out:
  if counts[ds]>=128:continue
  rows=files[k]
  if len(rows)!=len(urls):
   reasons[ds,'missing']+=1
   continue
  assert all(r['url'].endswith(url) for r,url in zip(rows,urls))
  if models[k]&families:
   reasons[ds,'family']+=1
   continue
  m=[fingerprint(r['file']) for r in rows]
  sha={r['sha'] for r in rows}
  if len(sha)!=len(rows) or sha&old or any((a^b).bit_count()<=4 for a in m for b in marks):
   reasons[ds,'duplicate']+=1
   continue
  marks.extend(m)
  old.update(sha)
  families.update(models[k])
  writer.writerows(rows)
  counts[ds]+=1
print(counts,reasons)
