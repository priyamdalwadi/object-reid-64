"""Post-lock exploratory domains. No updates to fitting or decision thresholds."""
import csv,hashlib,zipfile
from pathlib import Path
from quarter_final import BASE,digest,ROOT,subset,read,save,threadpool_limits
from turn import pack
from reference import support,affine
from center import center
from opposite import project,compare
from vehicle_nive import select,ZIP
import numpy as np


def key(x):
    return hashlib.sha256(x.encode()).digest()


def catalogs():
    for chair in (True,False):
        records={}
        def put(name):
            ids=set()
            for r in csv.DictReader((BASE/name).open(encoding='utf-8-sig')):
                k=r['spin' if chair else 'main_image']
                ids.add(k)
                records[k,int(r['degrees' if chair else 'photo_index'])]=r
            return sorted(ids,key=key)
        if chair:
            ids=put('abo-chairs.csv')+put('quarter-cal.csv')
            assert set(put('transfer-back.csv'))==set(ids[-12:])
        else:
            ids=put('abo-sneakers.csv')
        assert len(ids)==len(set(ids))==(110 if chair else 60)
        photos=[]
        for i,k in enumerate(ids):
            for j in ([0,1,2,3] if i<22 or i>=len(ids)-12 else [1+2*(i%2)]):
                r=records[k,j*90 if chair else j]
                p=Path('abo')/r['file']
                assert digest(p)==r['sha256']
                photos.append(p.read_bytes())
        yield 'chairs' if chair else 'sneakers',photos


def cars():
    p=Path('vehicles/nive-verified.zip')
    assert digest(p)==ZIP
    with zipfile.ZipFile(p) as z:
        tr,a=select(z,False,False,300)
        te,b=select(z,True,False,300)
        assert not tr&te
        return [z.read(i) for i in b[:22]+b[300:322]+b[600:]+a[:12]+a[300:312]]


def extract(photos,d,s):
    import cv2,torch
    from quarter_extract import crop,F
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    parts=[]
    fail=0
    with torch.inference_mode():
        for i in range(0,len(photos),16):
            rgb,_,lab,f=map(np.stack,zip(*(crop(cv2.imdecode(np.frombuffer(p,np.uint8),1)) for p in photos[i:i+16])))
            x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
            a=F.normalize(d((x-mean)/std).last_hidden_state[:,0])
            b=F.normalize(s((x-.5)/.5).pooler_output)
            parts.append((a.cpu().numpy(),b.cpu().numpy(),lab))
            fail+=f.sum()
    return dict(zip(['low','sig','lab'],map(np.vstack,zip(*parts)))),int(fail)


def main():
    import os
    os.environ['USE_TF']='0'
    from quarter_extract import Dinov2Model,SiglipVisionModel
    d=Dinov2Model.from_pretrained('models/dinov2-base',local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    lock=next(csv.DictReader((BASE/'final-lock.csv').open()))
    assert digest(ROOT/'final-fit.npz')==lock['sha'] and digest(ROOT/'log-base.npz')==lock['base']
    model=read('final-fit')
    rows=[]
    for name,photos in [*catalogs(),('cars',cars())]:
        unique=len(set(hashlib.sha256(p).digest() for p in photos))
        assert unique==len(photos),(name,unique,len(photos))
        z,fail=extract(photos,d,s)
        if name=='cars':
            idx=np.arange(12)
            refs=subset(z,np.column_stack([idx-24,idx-12,idx-24,idx-12]).ravel())
            gallery=subset(z,slice(22))
            probes=subset(z,slice(22,-24))
            y=np.arange(22)
        else:
            refs=subset(z,slice(-48,None))
            gallery=subset(z,slice(88))
            probes=subset(z,np.r_[np.arange(1,88,2),np.arange(88,len(photos)-48)])
            y=np.arange(44)//2
        m=center(subset(refs,slice(0,None,4)),.5)
        u,v=affine(support(refs),model,'mad')
        blob=pack(m,gallery,2) if name!='cars' else __import__('record64').encode(m,gallery)
        assert len(blob)==1408
        x=(project(compare(m,blob,probes)[1],model)-u)/v
        a,b=np.sort(x,axis=1)[:,-2:].T
        t=float(lock['raw'])
        accept=(b>a)&(b>=t)&(b+.5*(b-a)>=float(lock['winner']))
        n=len(y)
        right=x[:n].argmax(1)==y
        row=dict(dataset=name,distinct=unique,fallback=fail,known=n,correct=int(sum(right&accept[:n])),
                 wrong=int(sum(~right&accept[:n])),absent=len(x)-n,unknown=int(sum(accept[n:])),
                 pairs=x.size-n,false_pairs=int((x>=t).sum()-(x[np.arange(n),y]>=t).sum()))
        print(row,flush=True)
        rows.append(row)
    save(ROOT/'transfer-check.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
