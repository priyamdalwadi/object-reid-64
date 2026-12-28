"""Metadata-only audit. Never load catalog fields in the matcher."""
from collections import defaultdict,Counter
from functools import lru_cache
from itertools import chain
import csv,gzip,json,glob,unicodedata,re
from rotation import BASE,ROOT,save
from opposite_pool import groups
from final_eligible import CATS

FIELDS=['brand','color','model_number','model_name','parent_asin','item_id','3dmodel_id','images']


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',str(s or '')).casefold().split())


def tokens(s):
    return set(re.findall(r'[^\W_]+',s))


def catalog(ids):
    data={k:defaultdict(set) for k in ids}
    for file in sorted(glob.glob('abo/listings/metadata/*gz')):
        for line in gzip.open(file):
            if b'spin_id' not in line:
                continue
            d=json.loads(line)
            if d['spin_id'] not in data:
                continue
            r=data[d['spin_id']]
            for f in FIELDS:
                a=d.get(f) if f!='images' else [d.get('main_image_id'),*d.get('other_image_id',[])]
                for val in a if isinstance(a,list) else [a]:
                    s=norm(val.get('value') if isinstance(val,dict) else val)
                    if s:
                        r[f].add(s)
            for val in d.get('item_name',[]):
                tag=norm(val.get('language_tag')).replace('-','_')
                s=norm(val.get('value'))
                if tag.startswith('en') and s:
                    r['titles'].add((tag!='en_us',s))
    for r in data.values():
        assert r['item_id']
        r['title']=tokens(min(r['titles'])[1]) if r['titles'] else set()
        r['brands']=tokens(' '.join(r['brand']))
    return data


def match(a,b,cat):
    row={k:int(bool(a[k]&b[k])) if a[k] and b[k] else None for k in FIELDS}
    x,y=a['title'],b['title']
    for key in ['title','stripped','words']:
        if key=='stripped':
            x=x-a['brands']-tokens(norm(cat))
            y=y-b['brands']-tokens(norm(cat))
        if key=='words':
            x={s for s in x if not any(t.isnumeric() for t in s)}
            y={s for s in y if not any(t.isnumeric() for t in s)}
        row[key]=len(x&y)/len(x|y) if x and y else None
    return row


def main():
    pools=[g[:110] for g in groups()]
    new=list(csv.DictReader((BASE/'final-eligible.csv').open()))
    for c in CATS:
        pools.append([r['spin'] for r in new if r['category']==c and r['role']!='ref'][::4])
    assert len(set(chain(*pools)))==1047
    data=catalog(chain(*pools))
    errors=list(csv.DictReader((BASE/'rotation-pairs.csv').open()))
    cats={int(r['panel']):r['category'] for r in csv.DictReader((BASE/'rotation.csv').open())}
    false={(int(r['panel']),int(r['absent']),int(r['winner'])):int(r['count']) for r in errors}
    @lru_cache(None)
    def compare(i,a,b):
        return match(data[pools[i][a]],data[pools[i][b]],cats[i])
    # Recover exact accepted event galleries from the fixed score replay.
    from rotation import datasets,matrix,inputs,folds,gates,score,model,shifts,np,threadpool_limits
    events=Counter()
    alternatives=Counter()
    with threadpool_limits(1):
        train=inputs('role')
        cuts={c:gates(inner,.5) for c,inner,_ in folds(train)}
        for i,c,refs,d,z in datasets():
            t,g=cuts[c]
            for gal,u,_,s in shifts(score(matrix(refs,d,z),model(train,c))):
                b,a=np.sort(s,axis=1)[:,-2:].T
                win=gal[s.argmax(1)]
                for j in np.flatnonzero((a>=t)&(a>b)&(a+.5*(a-b)>=g)):
                    events[i,int(u[j]),int(win[j])]+=1
                    for k in gal:
                        if k!=win[j]:
                            alternatives[i,int(u[j]),int(k)]+=1
    assert dict(events)==false and sum(alternatives.values())==21*sum(events.values())
    all_pairs=Counter()
    weighted=Counter()
    details=[]
    for (i,a,b),count in false.items():
        n=len(pools[i])
        exposure=lambda k:min(22,(a-k)%n,(k-a)%n)
        details.append(dict(panel=i,category=cats[i],absent=a,winner=b,count=count,
                            exposure=exposure(b),reciprocal=int((i,b,a) in false),**compare(i,a,b)))
        for k in range(n):
            if k!=a:
                all_pairs[i,a,k]=1
                weighted[i,a,k]=exposure(k)
    save(ROOT/'catalog-pairs.csv',details)
    rows=[]
    for label,group in [('false_unique',dict.fromkeys(false,1)),('eligible_unique',all_pairs),
                        ('eligible_exposure',weighted),('false_events',events),('same_gallery',alternatives)]:
        for i in [*range(10),'all']:
            pairs=[(compare(*k),v) for k,v in group.items() if i=='all' or k[0]==i]
            if not pairs:
                continue
            row=dict(sample=label,panel=i,n=sum(v for _,v in pairs))
            for key in pairs[0][0]:
                m=sum(v for r,v in pairs if r[key] is not None)
                row[key+'_n']=m
                row[key]=sum(v*r[key] for r,v in pairs if r[key] is not None)/m if m else None
            rows.append(row)
            if i=='all':
                print(label,{k:round(v,3) if v is not None else None for k,v in row.items() if k not in ('sample','panel')})
    save(ROOT/'catalog-audit.csv',rows)
    print('sources',len({(i,a) for i,a,b in false}),'unordered',len({(i,*sorted([a,b])) for i,a,b in false}))


if __name__=='__main__':
    main()
