"""From CameraLab with original local weights."""
from band_grad import manifest,table
from sig_block import (SIG,HASH,torch,F,Dinov2Model,SiglipVisionModel,digest,
                       picture,Path,cv2,ThreadPoolExecutor,np,ROOT)
import time


def reflect(x):
    a,b=x.chunk(2,dim=3)
    return torch.cat([torch.cat([a,a.flip(3)],3),torch.cat([b.flip(3),b],3)])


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
    def encode(x,complete=True):
        z=reflect(x) if complete else x
        low=F.normalize(d((z-mean)/sd).last_hidden_state[:,0])
        high=F.normalize(s((z-.5)/.5).pooler_output)
        if complete:
            low,high=[F.normalize(sum(h.chunk(2))) for h in (low,high)]
        return torch.cat([low,high],dim=1)
    records=manifest()+[r for r in table('final-eligible') if r['role']=='ref']
    parts,coverage=[],[]
    start=time.perf_counter()
    with ThreadPoolExecutor(6) as pool:
        for i in range(0,len(records),16):
            images=np.stack(list(pool.map(picture,records[i:i+16])))
            x=F.avg_pool2d(torch.from_numpy(images).cuda().permute(0,3,1,2).float()/255,2)
            assert x.shape[1:]==(3,224,224)
            fg=(x.amin(1)*255<235)
            coverage.append(torch.stack([h.sum((1,2)) for h in fg.chunk(2,dim=2)],1).cpu().numpy())
            y=encode(x)
            if i==0:
                assert torch.equal(reflect(x.flip(3)),torch.cat(reflect(x).chunk(2)[::-1]))
                assert (F.cosine_similarity(y.reshape(-1,768),encode(x.flip(3)).reshape(-1,768))>.99999).all()
            parts.append(y.cpu().numpy())
            if i%1024==0:
                print(i,flush=True)
    result=np.vstack(parts)
    count=np.vstack(coverage)
    assert result.shape==(6216,1536) and np.allclose(np.linalg.norm(result.reshape(-1,768),axis=1),1)
    print('seconds, empty, low',time.perf_counter()-start,(count.min(1)==0).sum(),
          (10*count.min(1)<count.sum(1)).sum(),flush=True)
    for flag in [False,True]:
        for _ in range(5):
            encode(x[:1],flag)
        times=[]
        for _ in range(30):
            torch.cuda.synchronize()
            t=time.perf_counter()
            encode(x[:1],flag)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000)
        print('complete, warm median/p90 ms',flag,np.percentile(times,[50,90]),flush=True)
    np.savez(ROOT/'half-complete.npz',v=result,count=count,sha=[r['sha256'] for r in records])


if __name__=='__main__':
    run()
