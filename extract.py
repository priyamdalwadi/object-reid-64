"""Encode COIL-20 once. Cache is evaluation input only, not a retrieval index."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch
import torch.nn.functional as F
from bench import imgs

hub=Path(torch.hub.get_dir())
sys.path.insert(0,str(hub/'facebookresearch_dino_main'))
from vision_transformer import vit_small

@torch.inference_mode()
def extract(mirror=False):
    torch.set_num_threads(4)
    checkpoint=hub/'checkpoints/dino_deitsmall8_pretrain.pth'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()=='55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e'
    model=vit_small(patch_size=8)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.cuda().eval()
    print('weights bytes',sum(p.numel()*p.element_size() for p in model.parameters()))
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    rows=[]
    for i in range(1,21):
        pixels=np.stack([imgs[i,j] for j in range(72)])
        chunks=[]
        for batch in torch.from_numpy(pixels).split(12):
            x=F.interpolate(batch[:,None].cuda().float()/255,size=224,mode='bilinear',align_corners=False)
            chunks.append(F.normalize(model(((x.flip(-1) if mirror else x)-mean)/std)).cpu().numpy())
        rows.append(np.concatenate(chunks))
    print('peak CUDA bytes, batch 12',torch.cuda.max_memory_allocated())
    Path('features').mkdir(exist_ok=True)
    np.save('features/mirror.npy' if mirror else 'coil-cls.npy',np.stack(rows))

if __name__=='__main__': extract('--mirror' in sys.argv)
