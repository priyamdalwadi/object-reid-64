"""Same-dataset validation, followed by controlled stress tests."""
import json
import numpy as np
from fresh44 import panels,lock,aloi
from validate41 import evaluate,records,matcher,measurements,T,ANGLES
from matched43 import save,read
from transfer27 import decisions,SPLITS
from sat40 import err

def large(panel,m,k,cut=T):
    correct=wrong=fa=0
    for start in range(60):
        order=np.roll(np.arange(60),-start)
        ids=order[:k]
        queries=np.r_[ids,order[20:]]
        scores=m[:,queries][:,:,ids]
        best=scores.max(-1)
        unique=(scores==best[:,:,None]).sum(-1)==1
        accepted=unique&(best>=cut)
        win=ids[scores.argmax(-1)]
        true=win[:,:k]==ids
        correct+=int((accepted[:,:k]&true).sum())
        wrong+=int((accepted[:,:k]&~true).sum())
        fa+=int(accepted[:,k:].sum())
    known=60*72*k
    absent=60*72*40
    return dict(panel=panel,k=k,known=known,correct=correct,wrong=wrong,absent=absent,
                false_accept=fa,recognition=correct/known,wrong_rate=wrong/known,FA=fa/absent)

def stress(panel,s,cues,rec):
    bounds=rec[:,:,60:]
    base=err(cues,bounds)[...,1]
    alt=float(next(r['cutoff'] for r in read('rgb-controls') if
                   r['mode']=='saturation' and r['calibration']=='recalibrated'))
    assert abs(alt-.5381192102279885)<1e-10
    for shift in [None,-8,-4,0,4,8]:
        v=cues.copy()
        if shift is None:
            m=s+.5*base
            t=alt
        else:
            v[:,:,1]=np.clip(v[:,:,1]+shift/144,0,1)
            m=s+.5*(base-err(v,bounds)[...,1])
            t=T
            if shift==0:assert np.array_equal(m,s)
        counts=np.array([[[(z>=t).sum() for z in decisions(a,pool+off)]
                         for off in (0,20,40) for pool in SPLITS] for a in m])
        yield dict(panel=panel,mode='saturation' if shift is None else 'both',shift_px=shift,
                   recognition=counts[ANGLES.index(160),:,0].mean()/9504,
                   max_wrong=counts[:,:,1].max()/9504,max_FA=counts[:,:,2].max()/47520)

def main():
    assert panels==json.loads(lock.read_text())
    data=np.load('features/cue44.npy')
    results=[]
    gallery=[]
    framing=[]
    for j,ids in enumerate(panels):
        c=measurements(data[j*60:(j+1)*60],'top')
        q,h,r,b,f=records(ids,c)
        s=np.stack([v for _,v in matcher(q,h,r,c,b)])
        result=evaluate(ids,f'v2/ordinary{j}',f'v2/pairs{j}',zip(ANGLES,s),T)
        result.update(panel=j,blank=int(b.sum()),fallback=int(f.sum()),threshold=T)
        results.append(result)
        gallery.extend(large(j,s[ANGLES.index(160)],k) for k in [2,12,20])
        framing.extend(stress(j,s,c,r))
        row=next(x for x in framing if x['panel']==j and x['shift_px']==0)
        assert abs(row['recognition']-result['mean'])<1e-12 and row['max_FA']==result['worst_far']
    save('v2/gallery',gallery)
    save('v2/framing',framing)
    with open('v2/fresh.json','w') as f:json.dump(results,f,indent=2,default=lambda x:x.item())
if __name__=='__main__':
    with aloi.threadpool_limits(1):main()
