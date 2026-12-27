"""Shared texture and class features. Calibration examples precede the test set."""
from extract import torch,F,vit_small,hub,imgs
import numpy as np

def images():
    ext=np.load('features/ext.npz')
    return np.concatenate([ext['images'][::5],np.array([[imgs[i,v] for v in range(72)] for i in range(1,21)])])

@torch.inference_mode()
def run():
    model=vit_small(patch_size=8)
    model.load_state_dict(torch.load(hub/'checkpoints/dino_deitsmall8_pretrain.pth',map_location='cpu',weights_only=True))
    model.cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    result=[]
    for i,pix in enumerate(images()):
        chunks=[]
        for batch in torch.from_numpy(pix).split(12):
            x=F.interpolate(batch[:,None].cuda().float()/255,size=224,mode='bilinear',align_corners=False)
            x=torch.cat([x,x.flip(-1)])
            mask=(F.avg_pool2d(x,8).flatten(2).transpose(1,2)>.1).float()
            mask=mask/mask.sum(1,keepdim=True)
            layers=model.get_intermediate_layers((x-mean)/std,n=7)
            avg=[]; sd=[]
            for layer in [layers[0],layers[3]]:
                y=layer[:,1:]
                mu=(y*mask).sum(1)
                avg.append(F.normalize(mu))
                sd.append(F.normalize((((y-mu[:,None])**2)*mask).sum(1).sqrt()))
            parts=[F.normalize(layers[-1][:,0]),sum(avg),sum(sd)]
            combined=torch.stack([F.normalize(p.reshape(2,len(batch),-1).mean(0)) for p in parts],dim=1)
            chunks.append(combined.cpu().numpy())
        result.append(np.concatenate(chunks))
        if i%10==0: print(i)
    np.save('features/texture.npy',np.stack(result))
if __name__=='__main__': run()
