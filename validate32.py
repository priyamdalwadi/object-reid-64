"""One-shot untouched ALOI validation using the frozen round 31 method."""
from pathlib import Path
import json,random
from mix31 import mix
from score30 import ORDER,ANGLES,SPLITS,aloi,decisions,csv,np,banks,group,features
from rgb30 import prepare,cache

FRESH=random.Random(32).sample(sorted(set(range(1,1001))-set(ORDER+aloi.IDS)),60)
T=0.530568838119507

def run():
    assert FRESH==[int(n) for line in Path('review-32.md').read_text(encoding='utf8').splitlines()
                   if line.startswith('    ') for n in line.split()]
    prepare(FRESH)
    seen=set()
    for i in ORDER+FRESH:
        with np.load(cache(i)) as f:
            keys=set(f['hashes'].tolist())
            assert len(keys)==72 and not seen.intersection(keys)
            seen.update(keys)
    refs=banks(True)
    result=[]
    rows=[]
    for i in range(3):
        ids=FRESH[20*i:20*i+20]
        *_,blank,fall=features(ids)
        s=mix(group(ids,refs),2/3,3)
        for d,matrix in zip(ANGLES,s):
            for j,idx in enumerate(SPLITS):
                counts=[int((x>=T).sum()) for x in decisions(matrix,idx)]
                rows.append([i,j,d,*counts,int(blank[idx].sum()),int(fall[idx].sum())])
        x=np.array([a[3:6] for a in rows if a[0]==i]).reshape(12,5,3)
        r=x[:,:,0].mean(1)/9504
        wrong=x[:,:,1].max()/9504
        far=x[:,:,2].max()/47520
        ok=all([r[9]>=.85,r[:8].mean()>=.8875,r[0]>=.98,r[8]>=.512,r[10:].mean()>=.8123,far<.01,wrong<.01])
        result.append(dict(group=i,recall=r[9],worst_split=x[9,:,0].min()/9504,
            wrong=wrong,far=far,gap_far=x[9,:,2].max()/47520,initial=r[0],prior=r[:8].mean(),
            near=r[10:].mean(),probe90=r[8],blank=int(blank.sum()),fallback=int(fall.sum()),passed=ok))
    assert len(rows)==180
    with open('validation32.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['group','split','angle','correct','wrong','false_accept','blank_frames','fallback_frames'])
        w.writerows(rows)
    summary=dict(threshold=T,record_bytes=64,bank_bytes=sum(z.nbytes for pair in refs for z in pair),
        mean_recall=np.mean([g['recall'] for g in result]),worst_far=max(g['far'] for g in result),
        passed=all(g['passed'] for g in result),groups=result)
    print(json.dumps(summary,indent=2))
    Path('validation32.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    with aloi.threadpool_limits(1): run()
