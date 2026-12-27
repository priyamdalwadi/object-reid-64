"""Encode only the positive list from review 12."""
from pathlib import Path
import cv2
from zipfile import ZipFile
import numpy as np
from extract import torch,F,vit_small,hub
IDS=list(map(int,next(s for s in Path('review-12.md').read_text(encoding='utf8').splitlines() if s.startswith('    2 3')).split()))

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    model=vit_small(patch_size=8)
    model.load_state_dict(torch.load(hub/'checkpoints/dino_deitsmall8_pretrain.pth',map_location='cpu',weights_only=True))
    model.cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    features=[]
    images=[]
    with ZipFile('features/coil-100.zip') as z:
        for obj in IDS:
            pix=np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(f'coil-100/obj{obj}__{v}.png'),np.uint8),1),cv2.COLOR_BGR2GRAY) for v in range(0,360,5)])
            images.append(pix)
            chunks=[]
            for batch in torch.from_numpy(pix).split(12):
                x=F.interpolate(batch[:,None].cuda().float()/255,size=224,mode='bilinear',align_corners=False)
                chunks.append(F.normalize(model((x-mean)/std)).cpu().numpy())
            features.append(np.concatenate(chunks))
            if len(images)%10==0: print(len(images),'objects')
    np.savez('features/ext.npz',features=features,images=images,ids=IDS)
if __name__=='__main__': run()
