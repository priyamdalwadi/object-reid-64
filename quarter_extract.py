"""Appearance standardized per photograph. No view, file size or ID in descriptors."""
import hashlib,csv,sys
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from transformers import Dinov2Model,SiglipVisionModel
from threadpoolctl import threadpool_limits

ROOT=Path('abo')
OUT=Path('quarter_cache')
BASE=Path(__file__).parent
HASH='d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841'


def crop(im,rich=False,regions=False):
    support=(im.min(2)<235).astype('uint8')
    support=cv2.morphologyEx(support,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,marks,stats,_=cv2.connectedComponentsWithStats(support,8)
    select=stats[:,4]>max(8,support.size*.0005)
    select[0]=False
    mask=select[marks].astype('uint8')
    fallback=mask.mean()<.015
    if fallback:
        mask[:]=1
    x,y,w,h=cv2.boundingRect(mask)
    r=420/max(w,h)
    dx,dy=max(1,round(w*r)),max(1,round(h*r))
    b,a=(448-dy)//2,(448-dx)//2
    canvas=np.full((448,448,3),255,np.uint8)
    fg=np.where(mask[:,:,None]>0,im,255)[y:y+h,x:x+w]
    canvas[b:b+dy,a:a+dx]=cv2.resize(fg,(dx,dy),interpolation=cv2.INTER_AREA)
    mask=cv2.resize(mask[y:y+h,x:x+w],(dx,dy),interpolation=cv2.INTER_NEAREST)
    mask=cv2.erode(mask,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    obj=canvas[b:b+dy,a:a+dx]
    lab=cv2.cvtColor(obj,cv2.COLOR_BGR2LAB)
    gray=cv2.cvtColor(obj,cv2.COLOR_BGR2GRAY).astype('f')
    edge=np.abs(cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3))/4
    if regions==2:
        return gray,edge,mask
    if regions:
        return lab,edge,mask
    if rich:
        local=[]
        residual=np.abs(gray-cv2.GaussianBlur(gray,(0,0),1))
        ratio=np.mean([np.abs(gray-np.roll(gray,k,axis))>.1*np.maximum(gray,20)
                       for k in (-2,2) for axis in (0,1)],axis=0)
        for idx in np.array_split(np.arange(dy),8):
            m=mask[idx]
            if m.sum()<8:
                local.append(np.zeros(8))
                continue
            light,aa,bb=lab[idx][m].T
            lo,med,hi=np.percentile(light,[20,50,80])
            vals=[med,128+(aa.mean()-128)*3,128+(bb.mean()-128)*3,
                  50*np.log1p(edge[idx][m].mean()),lo,hi,255*ratio[idx][m].mean(),
                  60*np.log1p(residual[idx][m].mean())]
            local.append(1+np.clip(np.rint(vals),0,254))
        return np.asarray(local,dtype='uint8')
    def profile(n):
        v=[]
        for idx in np.array_split(np.arange(dy),n):
            m=mask[idx]
            if m.sum()<8:
                v.extend([0]*(16//n))
                continue
            color=[np.median(gray[idx][m])] if n==8 else list(lab[idx][m].mean(0))
            v.extend(color+[edge[idx][m].mean()*3])
        values=np.array(v)
        # No missing band has nonzero edge and vice versa is not assumed.
        for j,idx in enumerate(np.array_split(np.arange(dy),n)):
            if mask[idx].sum()>=8:
                sl=slice(j*(16//n),(j+1)*(16//n))
                values[sl]=1+np.clip(np.rint(values[sl]*254/255),0,254)
        return values.astype('uint8')
    return canvas[:,:,::-1],profile(8),profile(4),fallback


def manifest(name):
    if name=='fit':
        rows=[r for r in csv.DictReader((BASE/'local-training.csv').open()) if r['dataset']=='chairs']
        return [(r['key'],int(r['index'])*90,r['file'],r['sha']) for r in rows if int(r['index'])!=2]
    path=BASE/'abo-chairs.csv' if name=='dev' else ROOT/('quarter-'+name+'.csv')
    return [(r['spin'],int(r['degrees']),r['file'],r['sha256']) for r in csv.DictReader(path.open(encoding='utf-8-sig')) if int(r['degrees']) in (0,90,270)]


@torch.inference_mode()
def run(names):
    cv2.setNumThreads(1)
    folder=Path('models/dinov2-base')
    assert hashlib.sha256((folder/'model.safetensors').read_bytes()).hexdigest()==HASH
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    OUT.mkdir(exist_ok=True)
    for name in names:
        rows=manifest(name)
        assert all(deg==[0,90,270][i%3] for i,(_,deg,_,_) in enumerate(rows))
        assert len({r[0] for r in rows})*3==len(rows)
        values=[]
        for start in range(0,len(rows),8):
            imgs=[]
            for _,_,file,digest in rows[start:start+8]:
                raw=(ROOT/file).read_bytes()
                assert hashlib.sha256(raw).hexdigest()==digest
                imgs.append(crop(cv2.imdecode(np.frombuffer(raw,np.uint8),1)))
            rgb,a,b,f=map(np.stack,zip(*imgs))
            high=torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255
            low=F.avg_pool2d(high,2)
            def enc(x):
                return F.normalize(d((x-mean)/std).last_hidden_state[:,0]).cpu().numpy()
            sig=F.normalize(s((low-.5)/.5).pooler_output).cpu().numpy()
            values.append([enc(low),enc(high),sig,a,b,f])
        arrays={k:np.concatenate(v) for k,v in zip(['low','high','sig','gray','lab','fallback'],zip(*values))}
        print(name,len(rows),'fallback',arrays['fallback'].sum(),flush=True)
        np.savez(OUT/(name+'.npz'),ids=[r[0] for r in rows[::3]],**arrays)


if __name__=='__main__':
    with threadpool_limits(2):
        run(sys.argv[1:])
