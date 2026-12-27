"""Run the frozen review-26 experiment from rewind-lab."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tarfile
from itertools import combinations
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from verify_common import encode, evaluate, appearance

IDS=random.Random(2026).sample(range(1,1001),20)
T=0.6050025433301925
ROOT=Path('features')
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1')

def read(name):
    expected={f'{i}_r{a}.png' for i in IDS for a in range(0,360,5)}
    images={}
    with tarfile.open(ROOT/name) as archive:
        for entry in archive:
            key=entry.name.split('/')[-1]
            if name=='aloi_mask4.tar' and key.endswith('_c1.png'):
                key=key.replace('_c1.png','_r0.png')
            if key in expected:
                assert entry.isfile() and key not in images
                data=np.frombuffer(archive.extractfile(entry).read(),np.uint8)
                images[key]=cv2.imdecode(data,cv2.IMREAD_GRAYSCALE)
    assert len(images)==1440,(name,len(images))
    return np.array([[images[f'{i}_r{a}.png'] for a in range(0,360,5)] for i in IDS])

def crop(im,mask):
    rows,cols=np.where(mask>0)
    item=np.where(mask>0,im,0)[rows.min():rows.max()+1,cols.min():cols.max()+1]
    h,w=item.shape
    n=max(h,w)
    r,c=(n-h)//2,(n-w)//2
    square=np.zeros((n,n),np.uint8)
    square[r:r+h,c:c+w]=item
    return cv2.resize(square,(128,128),interpolation=cv2.INTER_LINEAR)

def inputs():
    raw=read('aloi_grey_red4_view.tar')
    mask=read('aloi_mask4.tar')
    assert raw.shape==mask.shape==(20,72,144,192)
    for im,m in zip(raw[:,0],mask[:,0]):
        assert im[m>0].mean()>im[m==0].mean(), 'frontal alignment check'
    assert len({im.tobytes() for row in raw for im in row})==1440
    return np.array([[crop(x,m) for x,m in zip(row,masks)] for row,masks in zip(raw,mask)])

def bank(seed=2026):
    ext=np.load(ROOT/'ext.npz')
    ids=list(map(int,next(l for l in Path('review-12.md').read_text(encoding='utf8').splitlines() if l.startswith('    2 3')).split()))
    assert ids==ext['ids'].tolist()
    x=ext['features'][np.arange(68)%5!=0]
    return [np.ascontiguousarray(a[:,::6]) for a in encode(x,np.load(ROOT/'siglip_external.npy'),seed)]

def embeddings(pix):
    import torch
    from torch.nn import functional as F
    from transformers import SiglipVisionModel
    hub=Path(torch.hub.get_dir())
    sys.path.insert(0,str(hub/'facebookresearch_dino_main'))
    from vision_transformer import vit_small
    checkpoint=hub/'checkpoints/dino_deitsmall8_pretrain.pth'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()=='55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e'
    dino=vit_small(patch_size=8)
    dino.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    dino.cuda().eval()
    sig=SiglipVisionModel.from_pretrained('models/siglip2').cuda().eval()
    def resize(x):
        return F.interpolate(x,size=224,mode='bilinear',align_corners=False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    a,b=[],[]
    with torch.inference_mode():
        for j,row in enumerate(pix):
            for batch in torch.from_numpy(row).split(12):
                x=(batch[:,None] if batch.ndim==3 else batch.permute(0,3,1,2)).cuda().float()/255
                a.append(F.normalize(dino((resize(x)-mean)/std)).cpu().numpy())
                views=torch.cat([resize(x),resize(F.pad(x,[13]*4))])
                z=sig(((views-.5)/.5).expand(-1,3,-1,-1)).pooler_output
                b.append(F.normalize(F.normalize(z).reshape(2,len(x),-1).mean(0)).cpu().numpy())
            if j%5==4: print('Encoded',j+1,flush=True)
    return np.vstack(a).reshape(len(pix),72,384),np.vstack(b).reshape(len(pix),72,768)

def count(scores,ids):
    good=wrong=absent=0
    for a,b in combinations(ids,2):
        x,y=scores[:,ids,a],scores[:,ids,b]
        winner=np.where((x>=T)&(x>y),a,np.where((y>=T)&(y>x),b,-1))
        genuine=np.isin(ids,[a,b])
        good+=int((winner==ids).sum())
        wrong+=int(((winner>=0)&genuine&(winner!=ids)).sum())
        absent+=int((winner[:,~genuine]>=0).sum())
    return good,wrong,absent

def validate(pix,features,refs,stem):
    q,g=encode(*features)
    h=np.array([[appearance(im) for im in row] for row in pix])
    assert np.isfinite(h).all()
    aux=np.rint(sum(np.roll(h,-k,axis=1) for k in (0,4,10,14))*(255/4)).astype('uint8')
    payload=np.concatenate([g,aux.reshape(20,72,16)],axis=-1).tobytes()
    rec=np.frombuffer(payload,np.uint8).reshape(20,72,64)
    assert rec[0,0].nbytes==64
    rows=[]
    for angle,scores in evaluate(rec,q,h,refs):
        assert np.isfinite(scores).all()
        for split in range(5):
            ids=np.roll(np.arange(20),-4*split)[8:]
            rows.append([split,angle,*count(scores,ids)])
    assert len(rows)==60
    with open(stem+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['split','angle','correct','wrong','false_accept'])
        w.writerows(rows)
    def recall(angles):
        return float(np.mean([a/9504 for _,d,a,_,_ in rows if d in angles]))
    result=dict(ids=IDS,threshold=T,record_bytes=rec[0,0].nbytes,bank_bytes=sum(x.nbytes for x in refs),
        images_sha256=hashlib.sha256(pix.tobytes()).hexdigest(),
        records_sha256=hashlib.sha256(payload).hexdigest(),
        true_gap=recall([160]),correct_by_split=[a for _,d,a,_,_ in rows if d==160],
        prior=recall(range(0,71,10)),initial=recall([0]),near=recall([-5,5]),probe90=recall([90]),
        max_wrong=max(r[3] for r in rows)/9504,max_false_accept=max(r[4] for r in rows)/47520)
    result['passed']=all([result['true_gap']>=.85,result['max_false_accept']<.01,
        result['max_wrong']<.01,result['prior']>=.8875,result['initial']>=.98,
        result['near']>=.8123,result['probe90']>=.512])
    print(json.dumps(result,indent=2))
    Path(stem+'.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(1):
        pix=inputs()
        refs=bank()
        validate(pix,embeddings(pix),refs,'aloi')
