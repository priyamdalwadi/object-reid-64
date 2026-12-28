"""Extra horizontal aspect variants, physical development set only."""
from time import perf_counter
from native_image import (cv2,np,OUT,torch,F,process,development_ids,load,tensor,
                          Dinov2Model,SiglipVisionModel)


def resize(im,mask,ratio):
    out=np.full((224,224,3),255,'u1')
    if mask.any():
        x,y,w,h=cv2.boundingRect(mask)
        rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        obj=np.where(mask[:,:,None]>0,rgb,255)[y:y+h,x:x+w]
        w=w*ratio
        a,b=max(1,round(210*w/max(w,h))),max(1,round(210*h/max(w,h)))
        j,k=(224-a)//2,(224-b)//2
        out[k:k+b,j:j+a]=cv2.resize(obj,(a,b),interpolation=cv2.INTER_LINEAR)
    return out


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    cache=np.load(OUT/'native-image.npz')
    ids=cache['ids']
    assert set(ids.ravel())==set(development_ids())
    images,masks=load(ids.ravel())
    items=list(zip(images.reshape(-1,144,192,3),masks.reshape(-1,144,192)))
    assert all(np.array_equal(resize(a,b,1),process((a,b))[0]) for a,b in items)
    d=Dinov2Model.from_pretrained('models/dinov2-base',local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    result=dict(ids=ids,width=masks.any(2).sum(2))
    for label,ratio in [('thin',.5),('wide',2)]:
        start=perf_counter()
        frames=np.stack([resize(a,b,ratio) for a,b in items])
        parts=[]
        for i in range(0,len(frames),16):
            x=torch.from_numpy(frames[i:i+16]).cuda().permute(0,3,1,2).float()/255
            a=F.normalize(s((x-.5)/.5).pooler_output)
            b=F.normalize(d(tensor(x,[.485,.456,.406],[.229,.224,.225])).last_hidden_state[:,0])
            parts.append((b.cpu().numpy(),a.cpu().numpy()))
        result[label+'_low'],result[label+'_sig']=map(np.vstack,zip(*parts))
        print(label,perf_counter()-start,flush=True)
    np.savez(OUT/'warp.npz',**result)


if __name__=='__main__':
    main()
