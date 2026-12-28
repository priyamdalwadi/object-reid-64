import os
os.environ['USE_TF']='0'
from distribution_extract import (cv2,Path,digest,crop,items,ROOT,groups,BASE,csv,CATS,np)
from quarter_extract import torch,F,HASH,Dinov2Model


def records():
    old={}
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite']:
        for r in csv.DictReader((BASE/(name+'.csv')).open()):
            old[r['spin'],int(r['degrees'])]=r
    refs=[[old[k,i] for k in g[-12:] for i in (0,90,180,270)] for g in groups()]
    new=list(csv.DictReader((BASE/'final-eligible.csv').open()))
    for c in CATS:
        refs.append([r for r in new if r['category']==c and r['role']=='ref'])
    for batch,ref in zip(items(),refs,strict=True):
        chosen=[r for g in batch[:22] for r in g]+[g[1+2*(j%2)] for j,g in enumerate(batch[22:])]
        yield chosen+ref


def image(r):
    p=Path('abo')/r['file']
    assert digest(p)==r['sha256']
    return crop(cv2.imread(str(p)))[0]


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    cache=[]
    empty=0
    for group in records():
        parts=[]
        for i in range(0,len(group),16):
            x=torch.from_numpy(np.stack([image(r) for r in group[i:i+16]])).cuda().permute(0,3,1,2)
            w=F.avg_pool2d((x.amin(1,keepdim=True)<235).float(),28).flatten(1)
            w=w*(w>=.5)
            missing=w.sum(1)==0
            empty+=int(missing.sum())
            w=F.normalize(w,p=1,dim=1)[:,:,None]
            outputs=d((F.avg_pool2d(x.float()/255,2)-mean)/std,output_hidden_states=True)
            cls=F.normalize(outputs.last_hidden_state[:,0])
            blocks=[cls]
            for layer in [9,12]:
                hidden=d.layernorm(outputs.hidden_states[layer])
                if layer==12:
                    assert torch.allclose(outputs.last_hidden_state,hidden,atol=1e-5)
                z=F.normalize(hidden[:,1:],dim=2)
                assert z.shape[1]==256
                mu=(z*w).sum(1)
                sd=(((z-mu[:,None])**2*w).sum(1)).sqrt()
                for v in [mu,sd]:
                    blocks.append(torch.where(missing[:,None],cls,F.normalize(v)))
            parts.append(torch.stack(blocks,1).cpu().numpy())
        cache.append(np.vstack(parts))
        print(len(cache),cache[-1].shape,empty,flush=True)
    np.savez(ROOT/'tokens.npz',*cache)


if __name__=='__main__':
    run()
