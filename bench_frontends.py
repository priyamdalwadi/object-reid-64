"""Paired synthetic stress test. No camera or saved images."""
import csv,json
from pathlib import Path
import numpy as np
import cv2
from threadpoolctl import threadpool_limits
from compare_camera import ARMS,Comparison,ComparisonEngine,summary
from rgb30 import selected

OUT=Path('frontends')

def groups():
    for j,ids in enumerate(json.loads(Path('v2/ids.json').read_text())):
        with open(f'v2/pairs{j}.csv') as f:
            pairs=[(int(r['a']),int(r['b'])) for r in csv.DictReader(f)]
        used={i for p in pairs for i in p}
        outsiders=[i for i in ids if i not in used][:10]
        assert len(used)==20 and len(outsiders)==10
        for index,((a,b),c) in enumerate(zip(pairs,outsiders)):
            yield j*10+index,dict(A=a,B=b,C=c)

def scene(im,truth,bg,shadow):
    if shadow:
        shifted=cv2.warpAffine(truth.astype('float32'),np.float32([[1,0,-28],[0,1,-12]]),(192,144))
        dark=cv2.GaussianBlur(shifted,(0,0),6)
        bg=np.rint(bg-85*dark[...,None]).astype('uint8')
    return np.where(truth[...,None],im,bg)

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def summarize(rows):
    results=[]
    for light in ['flat','shadow']:
        block=[r for r in rows if r['light']==light]
        s=summary(block)
        for arm in ARMS:
            x=[r for r in block if r['method']==arm]
            assert len(x)==220 and s[arm]['known']==40 and s[arm]['unfamiliar']==20
            valid=[r for r in x if not r['invalid'] and r['stage']=='test']
            lat=[r['front_ms']+r['compute_ms'] for r in valid]
            results.append(dict(scene=light,method=arm,**s[arm],
                iou_all=np.mean([r['iou'] for r in x]),
                median_front_ms=np.median([r['front_ms'] for r in x]),
                median_scored_ms=np.median(lat) if lat else '',
                p95_scored_ms=np.percentile(lat,95) if lat else ''))
    write('summary.csv',results)

def run():
    OUT.mkdir(exist_ok=True)
    panels=list(groups())
    ids=[i for _,group in panels for i in group.values()]
    assert len(set(ids))==60
    def load(name):
        return {k:v for k,v in selected(Path('features')/name,ids) if k[1] in (0,4,10,14,32)}
    images=load('aloi_red4_view.tar')
    masks=load('aloi_mask4.tar')
    engine=ComparisonEngine()
    bg=np.full((144,192,3),180,'uint8')
    truth=masks[ids[0],0]>0
    for _ in range(5):
        frame=scene(images[ids[0],0],truth,bg,False)
        engine.fronts(frame,bg)
        engine.extract(frame,truth.astype('uint8'))
    rows=[]
    for light in ['flat','shadow']:
        for group,labels in panels:
            trial=Comparison(engine)
            tasks=[('enroll',light,y,d) for y in 'AB' for d in (0,20,50,70)]
            tasks.extend(('test',light,y,160) for y in 'ABC')
            for step,task in enumerate(tasks):
                key=labels[task[2]],task[3]//5
                truth=masks[key]>0
                im=scene(images[key],truth,bg,light=='shadow')
                analysis=engine.fronts(im,bg)
                for row in trial.process(11*group+step,task,im,*analysis):
                    mask=analysis[0][row['method']][0]
                    iou=0. if mask is None else np.logical_and(mask,truth).sum()/max(1,np.logical_or(mask,truth).sum())
                    row.pop('time')
                    row.update(group=group,object_id=key[0],iou=iou)
                    rows.append(row)
            assert all(r.nbytes==64 for g in trial.gallery.values() for r in g.values())
            assert all(not x for x in trial.pending.values())
            if group%5==4:print(light,group+1,flush=True)
    assert len(rows)==1320
    write('trials.csv',rows)
    summarize(rows)

if __name__=='__main__':
    with threadpool_limits(1):run()
