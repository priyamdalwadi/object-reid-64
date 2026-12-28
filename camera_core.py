"""Offline single-object capture and frozen two-record verification."""
import os,sys,hashlib,csv,json,random
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
from camera_features import preprocess,desc,names
from board44 import decode,score

T=.44465957847848475
LIGHTS=['Room light','Changed room light','Steady flashlight']
ANGLES=[0,20,50,70]

def center(frame):
    h,w=frame.shape[:2]
    k=min(w//4,h//3)
    if k<48:raise ValueError('Camera resolution too low. Use 192 x 144 or higher.')
    x,y=(w-4*k)//2,(h-3*k)//2
    return cv2.resize(frame[y:y+3*k,x:x+4*k],(192,144),interpolation=cv2.INTER_AREA)

def segment(im,bg):
    delta=cv2.absdiff(cv2.GaussianBlur(im,(5,5),0),cv2.GaussianBlur(bg,(5,5),0))
    raw=(delta.max(2)>28).astype('uint8')
    raw=cv2.morphologyEx(raw,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    raw=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(raw)
    if n<2:return raw,'Place one object in view.'
    i=1+stats[1:,4].argmax()
    x,y,w,h,area=stats[i]
    mask=(labels==i).astype('uint8')
    if area<.025*raw.size:return mask,'Move the object closer or increase contrast.'
    if area>.65*raw.size or min(x,y,192-x-w,144-y-h)<2:
        return mask,'Outline touches the edge or is too large. Check the empty scene.'
    if raw.sum()>1.25*area:return mask,'Remove hands, shadows or extra objects.'
    if not (mask.astype(bool)&(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)>10)).any():
        return mask,'Object too dark. Check the light.'
    return mask,''

class Engine:
    def __init__(self):
        os.environ.update(HF_HUB_OFFLINE='1',USE_TF='0')
        import torch
        from transformers import SiglipVisionModel
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Check the NVIDIA driver and PyTorch.')
        hub=Path(torch.hub.get_dir())
        sys.path.insert(0,str(hub/'facebookresearch_dino_main'))
        from vision_transformer import vit_small
        cp=hub/'checkpoints/dino_deitsmall8_pretrain.pth'
        if hashlib.sha256(cp.read_bytes()).hexdigest()!='55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e':
            raise RuntimeError('DINO checkpoint mismatch.')
        net=vit_small(patch_size=8)
        net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
        self.net=net.cuda().eval()
        self.sig=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        with np.load('features/live_banks.npz') as f:
            self.refs=[(np.ascontiguousarray(f[u].reshape(-1,384)),decode(f[v].reshape(-1,48)))
                       for u,v in [('u','v'),('x','y')]]
        assert [len(u) for u,v in self.refs]==[648,720]
        self.proj=[]
        for shape in [(384,256),(768,128)]:
            q,r=np.linalg.qr(np.random.default_rng(2026).normal(size=shape))
            self.proj.append((q*np.sign(np.diag(r))).astype('f'))

    def extract(self,im,mask):
        import torch
        from torch.nn import functional as F
        rgb,h,fallback,blank=preprocess(im,mask)
        if blank or fallback:raise ValueError('No usable foreground.')
        features=desc(im,mask)
        c=np.array([features[names.index('s0')],features[names.index('top')]/144])
        def resize(x):return F.interpolate(x,size=224,mode='bilinear',align_corners=False)
        with torch.inference_mode():
            x=torch.from_numpy(rgb)[None].permute(0,3,1,2).cuda().float()/255
            a=F.normalize(self.net((resize(x)-self.mean)/self.std))
            z=self.sig((torch.cat([resize(x),resize(F.pad(x,[13]*4))])-.5)/.5).pooler_output
            b=F.normalize(F.normalize(z).mean(0,keepdim=True))
        return a.cpu().numpy()[0],b.cpu().numpy()[0],h[0],c

    def pack(self,views):
        if len(views)!=4:raise ValueError('Four views required')
        a,b,h,c=map(np.stack,zip(*views))
        code=[np.packbits((x@p).sum(0)>=0) for x,p in zip((a,b),self.proj)]
        z=np.rint(np.sqrt(h.mean(0))*63).astype('uint8')
        color=np.packbits(((z[:,None]>>np.arange(6))&1).astype('uint8'))
        bounds=np.rint(np.r_[c.min(0),c.max(0)]*255).astype('uint8')
        record=np.concatenate([*code,color,bounds])
        assert record.nbytes==64
        return record

    def compare(self,view,records,*,chroma4=False):
        a,b,h,c=view
        qa,qb=[x@p for x,p in zip((a,b),self.proj)]
        q=np.r_[2/3*qa/np.abs(qa).sum(),1/3*qb/np.abs(qb).sum()]
        return score(q,h,c,np.stack(records),self.refs,chroma4=chroma4)

def decide(s):
    if not np.isfinite(s).all():raise ValueError('Invalid scores.')
    return 'Unknown' if max(s)<T or s[0]==s[1] else 'AB'[int(np.argmax(s))]

def plan(seed):
    rng=random.Random(seed)
    tasks=[]
    for light in LIGHTS:
        tasks.append(('empty',light,'',None))
        if light==LIGHTS[0]:
            tasks.extend(('enroll',light,label,angle) for label in 'AB' for angle in ANGLES)
        tasks.extend(('test',light,label,160) for label in rng.sample('ABC',3))
    return tasks

def metrics(rows):
    test=[r for r in rows if r['stage']=='test' and not r['invalid']]
    known=[r for r in test if r['label']!='C']
    absent=[r for r in test if r['label']=='C']
    return dict(valid_tests=len(test),known=len(known),
        recognized=sum(r['prediction']==r['label'] for r in known),
        wrong_id=sum(r['prediction'] not in ('Unknown',r['label']) for r in known),
        direct_crossings=sum(int(r['direct']) for r in known),
        unfamiliar=len(absent),false_accepts=sum(r['prediction']!='Unknown' for r in absent),
        invalid_attempts=sum(bool(r['invalid']) for r in rows))

class Session:
    def __init__(self,engine,folder,seed):
        self.engine=engine
        self.folder=Path(folder)
        self.folder.mkdir(parents=True,exist_ok=False)
        self.seed=seed
        self.tasks=plan(seed)
        self.rows=[]
        self.index=0
        self.gallery=[]
        self.pending=[]
        self.bg=None
        self.save()

    @property
    def task(self):
        return self.tasks[self.index] if self.index<len(self.tasks) else None

    def save(self):
        data=dict(seed=self.seed,cutoff=T,completed=self.task is None,steps=self.index,
                  bytes_per_object=64,**metrics(self.rows))
        (self.folder/'summary.json').write_text(json.dumps(data,indent=2))

    def take(self,im):
        if self.task is None:raise ValueError('Session complete')
        stage,light,label,angle=self.task
        row=dict(time=datetime.now().isoformat(timespec='milliseconds'),step=self.index+1,
                 stage=stage,light=light,label=label,angle=angle,invalid='',prediction='',score_A='',score_B='',direct='')
        if stage=='empty':
            self.bg=im.copy()
        else:
            mask,row['invalid']=segment(im,self.bg)
            if not row['invalid']:
                try:view=self.engine.extract(im,mask)
                except ValueError as e:row['invalid']=str(e)
            if not row['invalid']:
                if stage=='enroll':
                    self.pending.append(view)
                    if len(self.pending)==4:
                        self.gallery.append(self.engine.pack(self.pending))
                        self.pending.clear()
                else:
                    s=self.engine.compare(view,self.gallery)
                    row.update(prediction=decide(s),score_A=float(s[0]),score_B=float(s[1]))
                    if label!='C':row['direct']=int(s[1 if label=='A' else 0]>=T)
        with (self.folder/'trials.csv').open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=row.keys())
            if not self.rows:w.writeheader()
            w.writerow(row)
        self.rows.append(row)
        if not row['invalid']:
            self.index+=1
            if self.task is None or self.task[0]=='empty':self.bg=None
        self.save()
        return row
