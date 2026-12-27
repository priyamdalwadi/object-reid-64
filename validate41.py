"""One packed record per active gallery identity. No screen scores enter the verifier."""
import json
from pathlib import Path
from screen41 import NEW
from rgb30 import prepare,cache
from cue39 import build
from hard38 import IDS,ROOT,aloi,features,packed,decode,np,csv,banks,ANGLES
from sat40 import interval,measurements
from transfer27 import SPLITS,decisions

T=.44465957847848475

def records(ids,cues,seed=2026):
    x,y,h,blank,fallback=features(ids)
    h=h[:,:,0]
    q,p=aloi.encode(x,y,seed)
    features60=packed(p,h,np.zeros((len(ids),72,3)))[:,:,:60]
    extra=interval(cues)
    payload=np.concatenate([features60,extra],-1).tobytes()
    rec=np.frombuffer(payload,np.uint8).reshape(len(ids),72,64)
    assert rec[0,0].nbytes==64
    return q,h,rec,blank,fallback

def matcher(q,h,rec,cues,blank,seed=2026):
    g=decode(rec[:,:,:48])
    z=np.unpackbits(rec[:,:,48:60],axis=-1).reshape(len(g),72,16,6)@(2.**np.arange(6))
    z=z/np.linalg.norm(z,axis=-1,keepdims=True)
    bounds=rec[:,:,60:]/255
    def near(a,c):
        return (a@c.reshape(-1,384).T).reshape(len(g),72,len(c),12).max(-1)
    ctx=[(near(q,decode(v)),near(g,u)) for u,v in banks(True,seed)]
    for d in ANGLES:
        scores=[]
        for j in range(72):
            i=(j+d//5)%72
            if d==160:assert (i-j-14)%72==18
            color=1-np.sqrt(np.maximum(0,1-np.sqrt(h[:,i])@z[:,j].T))
            penalties=[np.minimum(a[:,i,None],b[None,:,j]).max(-1) for a,b in ctx]
            v=cues[:,i,None]
            lo,hi=np.split(bounds[None,:,j],2,axis=-1)
            delta=np.abs(v-np.clip(v,lo,hi)).sum(-1)
            score=.75*(q[:,i]@g[:,j].T)+.25*color-.3*((1-2/3)*penalties[0]+(2/3)*penalties[1])-.5*delta
            assert np.isfinite(score).all()
            score[blank[:,i]]=-np.inf
            scores.append(score)
        yield d,np.stack(scores)

def write(name,header,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

def evaluate(ids,stem,screen,matrices,cut):
    with open(screen+'.csv') as f:
        pairs=[(ids.index(int(r['a'])),ids.index(int(r['b']))) for r in csv.DictReader(f)]
    assert len(set(sum(pairs,())))==20
    trial=[]
    directed=[]
    for d,s in matrices:
        for k in range(3):
            for split,pool in enumerate(SPLITS):
                values=decisions(s,pool+20*k)
                trial.append([k,split,d,*[int((v>=cut).sum()) for v in values]])
        clean=np.all((np.arange(72)[:,None]+[0,4,10,14,d//5])%72!=0,axis=1)
        for i,j in pairs:
            for a,b in [(i,j),(j,i)]:
                own,other=s[:,a,a],s[:,a,b]
                hit=(own>=cut)&(own>other)
                false=other>=cut
                directed.append([d,ids[a],ids[b],int(hit.sum()),int(false.sum()),int(clean.sum()),
                                 int(hit[clean].sum()),int(false[clean].sum())])
    assert len(trial)==180 and len(directed)==240
    write(stem,'group split angle correct wrong false_accept',trial)
    write(stem+'-pairs','angle query other correct direct_false clean_n clean_correct clean_false',directed)
    groups=[]
    for k in range(3):
        x=np.array([row[3:] for row in trial if row[0]==k]).reshape(12,5,3)
        r=x[:,:,0].mean(1)/9504
        wrong=x[:,:,1].max()/9504
        far=x[:,:,2].max()/47520
        ok=all([r[9]>=.85,r[:8].mean()>=.8875,r[0]>=.98,r[8]>=.512,r[10:].mean()>=.8123,far<.01,wrong<.01])
        groups.append(dict(recall=r[9],minimum=x[9,:,0].min()/9504,prior=r[:8].mean(),initial=r[0],
            near=r[10:].mean(),probe90=r[8],wrong=wrong,far=far,gap_far=x[9,:,2].max()/47520,passed=ok))
    p=np.array([row[3:] for row in directed if row[0]==160])
    return dict(groups=groups,mean=np.mean([g['recall'] for g in groups]),worst_far=max(g['far'] for g in groups),
        hard_recall=p[:,0].mean()/72,hard_far=p[:,1].mean()/72,worst_direction=p[:,1].max()/72,
        clean_recall=p[:,3].sum()/p[:,2].sum(),clean_far=p[:,4].sum()/p[:,2].sum(),
        passed=all(g['passed'] for g in groups) and bool(p[:,0].mean()/72>=.85 and p[:,1].mean()/72<.01))

def run():
    prepare(NEW)
    seen=set()
    for i in IDS+NEW:
        with np.load(cache(i)) as f:
            keys=set(f['hashes'].tolist())
            assert len(keys)==72 and not seen.intersection(keys)
            seen.update(keys)
    path=ROOT/'cue41.npy'
    if not path.exists():np.save(path,build(NEW))
    cues=measurements(np.load(path),'top')
    q,h,rec,blank,fallback=records(NEW,cues)
    result=evaluate(NEW,'validation41','screen41',matcher(q,h,rec,cues,blank),T)
    result.update(blank=int(blank.sum()),fallback=int(fallback.sum()),record_bytes=rec[0,0].nbytes,threshold=T)
    print(json.dumps(result,indent=2))
    Path('validation41.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    with aloi.threadpool_limits(1):run()
