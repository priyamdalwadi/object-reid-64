"""Cache only foreground tokens from physical development views."""
from time import perf_counter
from native_image import (load,cv2,np,OUT,torch,F,Dinov2Model,process,
                          tensor,development_ids)


def support(mask):
    out=np.zeros((224,224),'f')
    if mask.any():
        x,y,w,h=cv2.boundingRect(mask)
        a,b=max(1,round(210*w/max(w,h))),max(1,round(210*h/max(w,h)))
        j,k=(224-a)//2,(224-b)//2
        out[k:k+b,j:j+a]=cv2.resize(mask[y:y+h,x:x+w].astype('f'),(a,b),interpolation=cv2.INTER_LINEAR)
    return out.reshape(16,14,16,14).mean((1,3)).ravel()>=.5


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    prior=np.load(OUT/'native-image.npz')
    ids=prior['ids']
    assert set(ids.ravel())==set(development_ids())
    im,masks=load(ids.ravel())
    masks=masks.reshape(-1,144,192)
    use=np.stack([support(m) for m in masks])
    frames=np.stack([process(pair)[0] for pair in zip(im.reshape(-1,144,192,3),masks)])
    net=Dinov2Model.from_pretrained('models/dinov2-base',local_files_only=True).cuda().eval()
    layers=[6,9,12]
    parts={k:[] for k in layers}
    cls=[]
    start=perf_counter()
    for i in range(0,len(frames),16):
        x=torch.from_numpy(frames[i:i+16]).cuda().permute(0,3,1,2).float()/255
        sel=torch.from_numpy(use[i:i+16]).cuda()
        o=net(tensor(x,[.485,.456,.406],[.229,.224,.225]),output_hidden_states=True)
        cls.append(F.normalize(o.last_hidden_state[:,0]).cpu().numpy())
        for k in layers:
            h=net.layernorm(o.hidden_states[k])
            if k==12:
                assert torch.allclose(h,o.last_hidden_state,atol=1e-5)
            parts[k].append(F.normalize(h[:,1:][sel]).cpu().numpy())
    cosine=(np.vstack(cls)*prior['low']).sum(1)
    print('seconds',perf_counter()-start,'min_cos',cosine.min(),'empty',sum(~use.any(1)),'tokens',use.sum())
    assert cosine.min()>.99999
    for k in layers:
        np.savez(OUT/f'words-{k}.npz',ids=ids,count=use.sum(1),tokens=np.vstack(parts[k]))


if __name__=='__main__':
    run()
