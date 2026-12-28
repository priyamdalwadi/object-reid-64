from turn_input import load,development_ids,reserved_ids
import torch,cv2,sys,hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from transformers import CLIPVisionModelWithProjection
from quarter_extract import crop,Dinov2Model,SiglipVisionModel,OUT


def group(ids,z,n):
    centers=[0]
    while len(centers)<n:
        centers.append((z@z[centers].T).max(1).argmin())
    c=z[centers]
    slots=np.arange(len(ids))*n//len(ids)
    for _ in range(10):
        a,b=linear_sum_assignment(-(z@c.T)[:,slots])
        g=slots[b]
        c=np.stack([z[g==j].mean(0) for j in range(n)])
        c/=np.linalg.norm(c,axis=1,keepdims=True)
    return np.argsort(g,kind='stable')


def tensor(x,m,std):
    return (x-x.new_tensor(m)[None,:,None,None])/x.new_tensor(std)[None,:,None,None]


@torch.inference_mode()
def extract(ids,name,n):
    cv2.setNumThreads(1)
    ids=np.array(sorted(ids,key=lambda i:hashlib.sha256(str(i).encode()).hexdigest()))
    images,masks=load(ids)
    print('empty',int((masks.sum((2,3))==0).sum()),flush=True)
    frames=np.where(masks[...,None]>0,images,255)
    def batch(ims):
        pixels,_,lab,fail=zip(*(crop(im) for im in ims))
        x=torch.from_numpy(np.stack(pixels)).cuda().permute(0,3,1,2).float()/255
        return F.avg_pool2d(x,2),np.stack(lab),sum(fail)
    clip=CLIPVisionModelWithProjection.from_pretrained('../rewind-lab/models/clip',local_files_only=True).cuda().eval()
    parts=[]
    for i in range(0,len(ids),16):
        x=batch(frames[i:i+16,0])[0]
        y=tensor(x,[.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])
        parts.append(F.normalize(clip(y).image_embeds).cpu().numpy())
    del clip
    order=group(ids,np.vstack(parts),n)
    np.savetxt(OUT/(name+'.csv'),ids[order].reshape(n,-1).T,delimiter=',',fmt='%d')
    print('membership frozen',flush=True)
    d=Dinov2Model.from_pretrained('models/dinov2-base',local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    parts=[]
    fail=0
    flat=frames[order].reshape(-1,144,192,3)
    for i in range(0,len(flat),16):
        x,lab,k=batch(flat[i:i+16])
        fail+=k
        a=F.normalize(s((x-.5)/.5).pooler_output)
        b=F.normalize(d(tensor(x,[.485,.456,.406],[.229,.224,.225])).last_hidden_state[:,0])
        parts.append((b.cpu().numpy(),a.cpu().numpy(),lab))
    print('fallback',fail,flush=True)
    np.savez(OUT/(name+'.npz'),**dict(zip(['low','sig','lab'],map(np.vstack,zip(*parts)))))


if __name__=='__main__':
    extract(development_ids(),'turn-dev',3)
