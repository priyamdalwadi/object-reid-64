"""Aligned local DINO statistics for the ALOI development panels."""
from warp_extract import cv2,np,OUT,torch,F,development_ids,load,tensor,Dinov2Model,resize,perf_counter
from calibration import save


def support(mask,ratio):
    out=np.zeros((224,224),'f')
    if mask.any():
        x,y,w,h=cv2.boundingRect(mask)
        width=ratio*w
        a,b=max(1,round(210*width/max(width,h))),max(1,round(210*h/max(width,h)))
        j,k=(224-a)//2,(224-b)//2
        out[k:k+b,j:j+a]=cv2.resize(mask[y:y+h,x:x+w].astype('f'),(a,b),interpolation=cv2.INTER_LINEAR)
    return out.reshape(16,14,16,14).mean((1,3)).ravel()>=.5


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    native=np.load(OUT/'native-image.npz')
    warp=np.load(OUT/'warp.npz')
    ids=native['ids']
    assert set(ids.ravel())==set(development_ids()) and np.array_equal(ids,warp['ids'])
    images,masks=load(ids.ravel())
    items=list(zip(images.reshape(-1,144,192,3),masks.reshape(-1,144,192)))
    net=Dinov2Model.from_pretrained('models/dinov2-base',local_files_only=True).cuda().eval()
    store=dict(ids=ids)
    logs=[]
    for label,ratio in [('native',1),('thin',.5),('wide',2)]:
        start=perf_counter()
        old=native['low'] if ratio==1 else warp[label+'_low']
        use=np.stack([support(m,ratio) for _,m in items])
        count=use.sum(1)
        if ratio==1:
            assert np.array_equal(count,np.load(OUT/'words-12.npz')['count'])
        frames=np.stack([resize(a,b,ratio) for a,b in items])
        parts={str(k)+stat:[] for k in [6,9,12] for stat in ['mean','sd']}
        cls=[]
        for i in range(0,len(items),16):
            x=torch.from_numpy(frames[i:i+16]).cuda().permute(0,3,1,2).float()/255
            o=net(tensor(x,[.485,.456,.406],[.229,.224,.225]),output_hidden_states=True)
            cls.append(F.normalize(o.last_hidden_state[:,0]).cpu().numpy())
            sel=torch.from_numpy(use[i:i+16]).cuda()[:,:,None]
            denom=sel.sum(1).clamp_min(1)
            for k in [6,9,12]:
                h=net.layernorm(o.hidden_states[k])
                if k==12:
                    assert torch.allclose(h,o.last_hidden_state,atol=1e-5)
                assert h.shape[1:]==(257,768)
                t=F.normalize(h[:,1:],dim=2)
                mean=(sel*t).sum(1)/denom
                sd=(((t-mean[:,None])**2*sel).sum(1)/denom).sqrt()
                for name,part in [('mean',mean),('sd',sd)]:
                    parts[str(k)+name].append(part.cpu().numpy())
        cosine=(np.vstack(cls)*old).sum(1).min()
        assert cosine>.99999,cosine
        for key,data in parts.items():
            v=np.vstack(data)
            norm=np.linalg.norm(v,axis=1)
            fallback=(count<(2 if key.endswith('sd') else 1))|(norm<1e-8)
            v/=norm.clip(1e-8)[:,None]
            v[fallback]=old[fallback]
            assert np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5)
            store[label+key]=v
            for panel,idx in enumerate(np.split(np.arange(len(items)),3)):
                for angle in range(4):
                    ix=idx[angle::4]
                    logs.append(dict(aspect=label,mode=key,panel=panel,angle=90*angle,
                                     fallback=fallback[ix].sum(),usable_fallback=(fallback[ix]&native['valid'][ix]).sum(),
                                     min_count=count[ix].min(),mean_count=count[ix].mean(),min_cos=cosine))
        print(label,cosine,perf_counter()-start,flush=True)
    np.savez(OUT/'layers.npz',**store)
    save(OUT/'layers-coverage.csv',logs)


if __name__=='__main__':
    run()
