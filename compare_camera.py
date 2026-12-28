"""Camera comparison. Keep three independent 64-byte galleries, no cross-arm fallback."""
import csv, hashlib, json, os, time
from datetime import datetime
from pathlib import Path

import numpy as np
from camera_core import T, Engine, decide, plan, segment

ARMS=('background','box','mask')
SHA='55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152'
WEIGHTS=Path('models/yolo11n-seg.pt')


def elapsed(start):
    return (time.perf_counter()-start)*1000


class Detector:
    def __init__(self,path=WEIGHTS):
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
            raise RuntimeError('YOLO weights missing or checksum mismatch. See YOLO.md.')
        os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',
                          YOLO_CONFIG_DIR=str(Path('models/yolo-config').resolve()))
        Path(os.environ['YOLO_CONFIG_DIR']).mkdir(exist_ok=True)
        from ultralytics import YOLO, settings
        # Only adjust this application's local configuration.
        if Path(settings.file).resolve().parent==Path(os.environ['YOLO_CONFIG_DIR']) and settings.get('sync'):
            settings.update({'sync':False})
        self.model=YOLO(str(path),task='segment')

    def __call__(self,im):
        import torch
        result=self.model.predict(source=im,imgsz=640,conf=.25,iou=.7,device=0,
            half=False,retina_masks=True,save=False,show=False,verbose=False)[0]
        boxes=result.boxes.data.cpu().numpy()
        torch.cuda.synchronize()
        h,w=im.shape[:2]
        candidates=[i for i,(x,y,r,b,conf,cls) in enumerate(boxes)
                    if int(cls)!=0 and x<=w/2<r and y<=h/2<b]
        if not candidates:
            return None,None,'',None
        idx=max(candidates,key=lambda i:float(boxes[i,4]))
        x,y,r,b,conf,cls=boxes[idx]
        rect=np.zeros((h,w),np.uint8)
        rect[max(0,int(y)):min(h,int(np.ceil(b))),max(0,int(x)):min(w,int(np.ceil(r)))]=1
        mask=None
        if result.masks is not None:
            mask=(result.masks.data[idx].cpu().numpy()>0.5).astype('uint8')
            if mask.shape!=(h,w):raise RuntimeError('Unexpected YOLO mask dimensions')
            if not mask.any():mask=None
        return rect,mask,result.names[int(cls)],float(conf)


class ComparisonEngine(Engine):
    def __init__(self):
        super().__init__()
        self.detector=Detector()
        self.detector(np.zeros((144,192,3),np.uint8))

    def fronts(self,im,bg):
        start=time.perf_counter()
        fg,error=segment(im,bg)
        bg_ms=elapsed(start)
        start=time.perf_counter()
        box,mask,name,conf=self.detector(im)
        yolo_ms=elapsed(start)
        return dict(background=(None if error else fg,error,bg_ms),
                    box=(box,'' if box is not None else 'no_center_detection',yolo_ms),
                    mask=(mask,'' if mask is not None else 'no_center_mask',yolo_ms)),name,conf


def summary(rows):
    out={}
    tests=[r for r in rows if r['stage']=='test']
    joint={r['step'] for r in tests if r['label']!='C'}-{r['step'] for r in tests if r['invalid']}
    for arm in ARMS:
        own=[r for r in rows if r['method']==arm]
        obj=[r for r in own if r['stage']!='empty']
        known=[r for r in own if r['stage']=='test' and r['label']!='C']
        valid=[r for r in known if not r['invalid']]
        absent=[r for r in own if r['stage']=='test' and r['label']=='C']
        scored=[r for r in absent if not r['invalid']]
        out[arm]=dict(frames=len(obj),detected=sum(r['detected'] for r in obj),
            enrolled=sum(r['packed_bytes']==64 for r in own),
            known=len(known),known_scored=len(valid),
            recognized=sum(r['prediction']==r['label'] for r in valid),
            wrong_id=sum(r['prediction'] not in ('Unknown',r['label']) for r in valid),
            direct_crossings=sum(r['direct'] for r in valid),
            joint_known=len(joint),joint_correct=sum(r['prediction']==r['label'] for r in valid if r['step'] in joint),
            unfamiliar=len(absent),unfamiliar_scored=len(scored),
            false_accepts=sum(r['prediction']!='Unknown' for r in scored),
            rejected_unfamiliar=sum(r['prediction']=='Unknown' for r in scored))
    return out


class GuardEngine(ComparisonEngine):
    """Opt-in only. Gallery records use a different 64-byte layout."""
    layout='guard'

    def extract(self,im,mask):
        import light64
        return light64.extract(self,im,mask)

    def pack(self,views):
        import light64
        return light64.pack(self,views,self.layout)

    def compare(self,view,records):
        import light64
        return light64.compare(self,view,records,self.layout)[0]


class Comparison:
    def __init__(self,engine):
        self.engine=engine
        self.gallery={a:{} for a in ARMS}
        self.pending={a:{} for a in ARMS}

    def process(self,step,task,im,fronts,category,confidence):
        stage,light,label,angle=task
        rows=[]
        stamp=datetime.now().isoformat(timespec='milliseconds')
        for arm in ARMS:
            mask,error,front_ms=fronts[arm]
            row=dict(time=stamp,step=step,stage=stage,light=light,label=label,angle=angle,
                     method=arm,detected=mask is not None,invalid=error,prediction='',score_A='',score_B='',
                     direct='',packed_bytes=0,category=category if arm!='background' else '',
                     confidence=confidence if arm!='background' else '',front_ms=front_ms,compute_ms=0.)
            start=time.perf_counter()
            guarded=getattr(self.engine,'layout',None)=='guard'
            if guarded:
                row.update(before_A='',before_B='',brightness_veto='')
            gallery=self.gallery[arm]
            pending=self.pending[arm]
            view=None
            if mask is not None:
                try:view=self.engine.extract(im,mask)
                except ValueError as e:row['invalid']=str(e)
            if stage=='enroll':
                if view is not None:pending[label,angle]=view
                if angle==70:
                    views=[pending.pop((label,d),None) for d in (0,20,50,70)]
                    if all(v is not None for v in views):
                        record=self.engine.pack(views)
                        if record.nbytes!=64:raise RuntimeError('Payload budget violated')
                        gallery[label]=record
                        row['packed_bytes']=64
                    elif not row['invalid']:row['invalid']='missing_earlier_view'
            elif stage=='test' and view is not None:
                if len(gallery)!=2:row['invalid']='incomplete_gallery'
                else:
                    records=[gallery['A'],gallery['B']]
                    if guarded:
                        import light64
                        s,before=light64.compare(self.engine,view,records,'guard')
                        row.update(before_A=float(before[0]),before_B=float(before[1]),
                                   brightness_veto=int(decide(before)!='Unknown' and decide(s)=='Unknown'))
                    else:
                        s=self.engine.compare(view,records)
                    row.update(prediction=decide(s),score_A=float(s[0]),score_B=float(s[1]))
                    if label!='C':row['direct']=int(s[1 if label=='A' else 0]>=T)
            row['compute_ms']=elapsed(start)
            rows.append(row)
        return rows


class CompareSession(Comparison):
    def __init__(self,engine,folder,seed):
        super().__init__(engine)
        self.folder=Path(folder)
        self.folder.mkdir(parents=True,exist_ok=False)
        self.seed=seed
        self.tasks=plan(seed)
        self.rows=[]
        self.index=0
        self.bg=None
        self.current=None
        self.analysis=None
        self.save()

    @property
    def task(self):
        return self.tasks[self.index] if self.index<len(self.tasks) else None

    def analyze(self,im):
        if self.current is not im:
            self.analysis=self.engine.fronts(im,self.bg)
            self.current=im
        return self.analysis

    def save(self):
        data=dict(seed=self.seed,cutoff=T,completed=self.task is None,steps=self.index,
                  layout=getattr(self.engine,'layout','original'),
                  bytes_per_object_per_method=64,weights_sha256=SHA,results=summary(self.rows))
        (self.folder/'summary.json').write_text(json.dumps(data,indent=2))

    def take(self,im):
        if self.task is None:raise ValueError('Session complete')
        if self.task[0]=='empty':
            self.bg=im.copy()
            fronts={a:(None,'',0.) for a in ARMS}
            analysis=fronts,'',None
        else:
            analysis=self.analyze(im)
        rows=self.process(self.index+1,self.task,im,*analysis)
        with (self.folder/'trials.csv').open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            if not self.rows:w.writeheader()
            w.writerows(rows)
        self.rows.extend(rows)
        self.index+=1
        self.current=self.analysis=None
        if self.task is None or self.task[0]=='empty':self.bg=None
        self.save()
        return dict(step=self.index,invalid='',prediction='hidden' if rows[0]['stage']=='test' else '')
