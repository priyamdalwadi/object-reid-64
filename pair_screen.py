from turn_extract import load,torch,cv2,crop,np,F,tensor,CLIPVisionModelWithProjection,OUT


@torch.inference_mode()
def screen(ids):
    cv2.setNumThreads(1)
    images,masks=load(ids)
    frames=np.where(masks[:,0,:,:,None]>0,images[:,0],255)
    clip=CLIPVisionModelWithProjection.from_pretrained('../rewind-lab/models/clip',local_files_only=True).cuda().eval()
    parts=[]
    for i in range(0,len(ids),16):
        x=torch.from_numpy(np.stack([crop(im)[0] for im in frames[i:i+16]])).cuda().permute(0,3,1,2).float()/255
        y=tensor(F.avg_pool2d(x,2),[.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])
        parts.append(F.normalize(clip(y).image_embeds).cpu().numpy())
    return np.vstack(parts)


def choose(z):
    s=np.triu(z@z.T,k=1)
    s[np.tril_indices(len(z))]=-np.inf
    used=set()
    sim=z@z.T
    while np.isfinite(s).any():
        i,j=np.unravel_index(s.argmax(),s.shape)
        used.update([i,j])
        yield_pair=[i,j]
        near=np.maximum(sim[i],sim[j])
        for k in [i,j]:
            s[:,k]=s[k,:]=-np.inf
        for _ in range(2):

            # Last singleton has no finite off-diagonal entries.
            valid=np.array([k not in used for k in range(len(z))])
            k=np.where(valid,near,-np.inf).argmax()
            yield_pair.append(k)
            used.add(k)
            s[:,k]=s[k,:]=-np.inf
        yield yield_pair,sim[i,j]


if __name__=='__main__':
    ids=np.loadtxt(OUT/'turn-dev.csv',delimiter=',',dtype=int).T
    z=screen(ids.ravel()).reshape(3,140,-1)
    with (OUT/'quartets.csv').open('w') as f:
        print('group,a,b,u,v,cosine',file=f)
        for i in range(3):
            for row,cos in choose(z[i]):
                print(i,*ids[i,row],cos,sep=',',file=f)
