"""Warm batch-one CUDA encoder latency on the 60 v1 frontal crops."""
import sys, time, json, hashlib
from pathlib import Path
import numpy as np
from screen41 import NEW,ROOT,selected,preprocess
import torch
from torch.nn import functional as F
from transformers import SiglipVisionModel

def crops():
    def first(name):
        return {i:v for (i,j),v in selected(ROOT/name,NEW) if j==0}
    masks=first('aloi_mask4.tar')
    images=first('aloi_red4_view.tar')
    return np.stack([preprocess(images[i],masks[i])[0] for i in NEW])

@torch.inference_mode()
def bench():
    hub=Path(torch.hub.get_dir())
    sys.path.insert(0,str(hub/'facebookresearch_dino_main'))
    from vision_transformer import vit_small
    cp=hub/'checkpoints/dino_deitsmall8_pretrain.pth'
    assert hashlib.sha256(cp.read_bytes()).hexdigest()=='55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e'
    net=vit_small(patch_size=8)
    net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
    net.cuda().eval()
    sig=SiglipVisionModel.from_pretrained('models/siglip2').cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    inputs=torch.from_numpy(crops())
    def run(t):
        x=inputs[t%len(inputs)][None].permute(0,3,1,2).cuda().float()/255
        def resize(y):return F.interpolate(y,size=224,mode='bilinear',align_corners=False)
        a=F.normalize(net((resize(x)-mean)/std))
        views=torch.cat([resize(x),resize(F.pad(x,[13]*4))])
        z=sig((views-.5)/.5).pooler_output
        b=F.normalize(F.normalize(z).mean(0,keepdim=True))
        return a.cpu().numpy(),b.cpu().numpy()
    for i in range(20):run(i)
    torch.cuda.synchronize()
    baseline=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ms=[]
    outputs=[]
    for i in range(200):
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        y=run(i)
        torch.cuda.synchronize()
        ms.append((time.perf_counter_ns()-start)/1e6)
        outputs.append(y)
    peak=torch.cuda.max_memory_allocated()
    cosine=[]
    for i,oid in enumerate(NEW):
        with np.load(ROOT/f'rgb30-{oid}.npz') as f:
            cosine.append([float(a[0]@f[key][0]) for a,key in zip(outputs[i],['x','y'])])
    assert np.min(cosine)>.999
    return dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                iterations=len(ms),median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
                resident_bytes=baseline,peak_bytes=peak,increment_bytes=peak-baseline,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),min_cosine=np.min(cosine,0).tolist())
if __name__=='__main__':
    print(json.dumps(bench(),indent=2))
