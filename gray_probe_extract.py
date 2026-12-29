"""From CameraLab with original local weights. Cache stays local."""
from band_grad import manifest
from sig_block import (SIG,HASH,torch,F,Dinov2Model,SiglipVisionModel,digest,
                       picture,Path,cv2,ThreadPoolExecutor,np,ROOT)
import time


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    loc=Path('models/dinov2-base')
    sig=Path('models/siglip2')
    assert digest(loc/'model.safetensors')==HASH and digest(sig/'model.safetensors')==SIG
    d=Dinov2Model.from_pretrained(loc,local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained(sig,local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    weights=torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]
    def encode(rgb):
        gray=(rgb*weights).sum(1,keepdim=True).repeat(1,3,1,1)
        low=F.normalize(d((gray-mean)/sd).last_hidden_state[:,0])
        high=F.normalize(s((gray-.5)/.5).pooler_output)
        return torch.cat([low,high],dim=1)
    records=manifest()
    parts=[]
    start=time.perf_counter()
    with ThreadPoolExecutor(6) as pool:
        for i in range(0,len(records),16):
            images=np.stack(list(pool.map(picture,records[i:i+16])))
            x=F.avg_pool2d(torch.from_numpy(images).cuda().permute(0,3,1,2).float()/255,2)
            parts.append(encode(x).cpu().numpy())
            if i%1024==0:
                print(i,flush=True)
    elapsed=time.perf_counter()-start
    for _ in range(5):
        encode(x[:1])
    times=[]
    for _ in range(30):
        torch.cuda.synchronize()
        t=time.perf_counter()
        encode(x[:1])
        torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1000)
    result=np.vstack(parts)
    assert result.shape==(6024,1536)
    assert np.allclose(np.linalg.norm(result.reshape(-1,768),axis=1),1,atol=1e-5)
    print('batch seconds, warm ms median p90',elapsed,np.percentile(times,[50,90]))
    np.savez(ROOT/'gray-probe.npz',v=result,sha=np.array([r['sha256'] for r in records]))


if __name__=='__main__':
    run()
