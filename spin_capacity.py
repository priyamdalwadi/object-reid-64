"""From CameraLab. Listing metadata and filenames only."""
from family_pool import BASE,ROOT,csv,gzip,json,re,defaultdict,Counter


def inventory(components=False):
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
    token=re.compile(rb'(?<![0-9a-zA-Z])[a-f0-9]{8}(?![0-9a-zA-Z])')
    seen=set()
    explicit=set()
    for folder in (ROOT,BASE):
        for path in folder.rglob('*.csv'):
            if path.name=='spin-capacity.csv':
                continue
            with path.open('rb') as f:
                for line in f:
                    seen.update(v.decode() for v in token.findall(line))
            with path.open(encoding='utf-8-sig') as f:
                reader=csv.DictReader(f)
                keys={'spin','spin_id'}&set(reader.fieldnames or [])
                if keys:
                    for r in reader:
                        explicit.update(r[k] for k in keys if r.get(k))
    for path in ROOT.rglob('*'):
        if path.suffix.lower() in {'.jpg','.jpeg','.webp','.png'}:
            seen.update(v.decode() for v in token.findall(path.name.encode()))
        elif path.name in {'aux-list.json','footwear.json'}:
            seen.update(v.decode() for v in token.findall(path.read_bytes()))
    seen.update(explicit)
    families=defaultdict(set)
    for k in parent:
        families[root(k)].add(k)
    if components:
        return families,valid,cats,seen
    counts=defaultdict(Counter)
    for members in families.values():
        types=set.union(*(cats[k] for k in members))
        cat=next(iter(types)) if len(types)==1 else '*multiple*'
        c=counts[cat]
        c['spins']+=len(members)
        c['families']+=1
        if members&seen:
            c['seen']+=1
        elif not members&valid:
            c['missing']+=1
        elif members<=valid:
            c['valid']+=1
        else:
            c['mixed']+=1
    rows=[]
    for cat,c in counts.items():
        assert c['families']==sum(c[k] for k in ['valid','mixed','missing','seen'])
        rows.append(dict(category=cat,**{k:c[k] for k in ['spins','families','seen','valid','mixed','missing']},
                         eligible=0 if cat=='*multiple*' else c['valid']+c['mixed']))
    rows.sort(key=lambda r:(-r['eligible'],r['category']))
    assert sum(r['spins'] for r in rows)==len(parent)>8000
    with (ROOT/'spin-capacity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(len(parent),len(families),len(set(parent)&seen),len(rows),'unresolved',len(explicit-set(parent)))
    print([(r['category'],r['eligible']) for r in rows if r['eligible']>=23])


if __name__=='__main__':
    inventory()
