from opposite_pool import groups,BASE,csv,Path
from quarter_final import ROOT,digest
import numpy as np
import os
os.environ['USE_TF']='0'
import torch,cv2
from quarter_extract import HASH,crop,Dinov2Model,SiglipVisionModel,F


@torch.inference_mode()
def extract(records,name,allow_same_spin=False):
    cv2.setNumThreads(1)
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    parts=[]
    fallback=0
    if allow_same_spin:
        owner={}
        for r in records:
            assert owner.setdefault(r['sha256'],r['spin'])==r['spin']
    else:
        assert len(set(r['sha256'] for r in records))==len(records)
    for start in range(0,len(records),16):
        batch=[]
        for r in records[start:start+16]:
            path=Path('abo')/r['file']
            assert digest(path)==r['sha256']
            batch.append(crop(cv2.imread(str(path))))
        rgb,_,lab,f=map(np.stack,zip(*batch))
        fallback+=int(f.sum())
        x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
        sig=F.normalize(s((x-.5)/.5).pooler_output)
        low=F.normalize(d((x-mean)/std).last_hidden_state[:,0])
        parts.append((low.cpu().numpy(),sig.cpu().numpy(),lab))
        if start%512==0:
            print(start,flush=True)
    print('fallback',fallback,flush=True)
    np.savez(ROOT/(name+'.npz'),**dict(zip(['low','sig','lab'],map(np.vstack,zip(*parts)))))


if __name__=='__main__':
    records={}
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite']:
        for r in csv.DictReader((BASE/(name+'.csv')).open()):
            records[r['spin'],int(r['degrees'])]=r
    items=[records[k,i] for g in groups() for k in g for i in (0,90,180,270)]
    extract(items,'opposite')
