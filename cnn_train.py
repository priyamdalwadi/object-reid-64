"""Cross-fitted physical CNN training. Only derived development embeddings cached."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from time import perf_counter
import torch
from torch import nn
from torch.nn import functional as F
from cnn_frames import split,ROOT,np,development_ids
from invariant import save,frames


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        previous=4
        for width in (16,32,64,96):
            layers.extend([nn.Conv2d(previous,width,3,2,1,bias=False),nn.BatchNorm2d(width),nn.SiLU()])
            previous=width
        self.blocks=nn.Sequential(*layers)
        self.proj=nn.Linear(192,96)

    def forward(self,x):
        x=self.blocks(x.permute(0,3,1,2).float()/255)
        pooled=torch.cat([x.mean((2,3)),x.std((2,3),unbiased=False)],1)
        return F.normalize(self.proj(pooled))


def fit(pixels,valid,train,views,targets):
    torch.manual_seed(2026)
    rng=np.random.default_rng(2026)
    assert not np.intersect1d(train,targets).size
    stride=72//views
    use=valid[train,::stride]
    good=use&np.roll(use,-views//4,axis=1)
    assert good.any(1).all()
    choices=np.stack([rng.choice(len(train),48,replace=False) for _ in range(400)])
    draw=rng.random(choices.shape)
    cdf=good.cumsum(1)/good.sum(1,keepdims=True)
    starts=(cdf[choices]<=draw[:,:,None]).sum(2)
    assert good[choices,starts].all()
    a=train[choices]*72+starts*stride
    b=train[choices]*72+(starts*stride+18)%72
    idx=torch.from_numpy(np.hstack([a,b])).cuda()
    net=Tiny().cuda()
    model_bytes=sum(v.numel()*v.element_size() for v in net.state_dict().values())
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    labels=torch.arange(48,device='cuda')
    torch.cuda.synchronize()
    start=perf_counter()
    for batch in idx:
        one,two=net(pixels[batch]).chunk(2)
        s=one@two.T/.1
        loss=.5*(F.cross_entropy(s,labels)+F.cross_entropy(s.T,labels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    last=loss.item()
    elapsed=perf_counter()-start
    assert np.isfinite(last)
    net.eval()
    start=perf_counter()
    with torch.inference_mode():
        ix=torch.from_numpy((72*targets[:,None]+np.arange(0,72,18)).ravel()).cuda()
        out=torch.cat([net(pixels[g]) for g in ix.split(96)]).cpu().numpy()
    seconds=perf_counter()-start
    assert np.isfinite(out).all()
    result=np.zeros((1680,96),'f')
    result[frames(targets)]=out
    return result,dict(train=len(train),eligible_pairs=good.sum(),model_bytes=model_bytes,
                       final_loss=last,seconds=elapsed,inference_frames=len(ix),inference_seconds=seconds)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    old=np.load(ROOT/'physical.npz')
    data=np.load(ROOT/'cnn-frames.npz')
    assert set(data['ids'])==set(development_ids()) and np.array_equal(old['ids'].ravel(),data['ids'])
    pixels=torch.from_numpy(data['pixels'].reshape(-1,64,64,4)).cuda()
    valid=data['valid']
    rows=[]
    for i in range(3):
        test,learn,cal,refs=split(old,i)
        for j,held in enumerate([*np.split(learn,4),None]):
            train=learn if held is None else np.setdiff1d(learn,held)
            targets=np.r_[refs,cal,test] if held is None else np.r_[refs,held]
            for views in [4,72]:
                result,log=fit(pixels,valid,train,views,targets)
                np.savez(ROOT/f'cnn-{i}-{j}-{views}.npz',result=result,train=train,targets=targets,ids=data['ids'])
                print(i,j,views,log['seconds'],log['final_loss'],flush=True)
                rows.append(dict(panel=i,fold=j,views=views,**log))
    save(ROOT/'cnn-training.csv',rows)


if __name__=='__main__':
    main()
