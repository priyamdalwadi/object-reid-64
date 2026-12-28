from physical_extract import development_ids,load,cv2,np,OUT,ThreadPoolExecutor
from quarter_extract import torch,F,Dinov2Model,SiglipVisionModel
from turn_extract import tensor


def profile(im,support):
    mask=cv2.erode(support,np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    if mask.sum()<8:
        return np.zeros((4,6),'u1')
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    l,a,b=cv2.cvtColor(im,cv2.COLOR_RGB2Lab)[mask].astype('f').T
    lap=abs(cv2.Laplacian(gray,cv2.CV_32F)[mask])
    grad=np.hypot(cv2.Sobel(gray,-1,1,0)[mask],cv2.Sobel(gray,-1,0,1)[mask])/4
    x=np.stack([l,2*np.hypot(a-128,b-128),48*np.log1p(lap),48*np.log1p(grad),a,b])
    return (np.rint(np.quantile(x,[.125,.375,.625,.875],axis=1)).clip(0,254)+1).astype('u1')


def process(item):
    frame,mask=item
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    p=profile(rgb,mask)
    out=np.full((224,224,3),255,'u1')
    if not mask.any():
        return out,p,np.zeros(6)
    x,y,w,h=cv2.boundingRect(mask)
    obj=np.where(mask[:,:,None]>0,rgb,255)[y:y+h,x:x+w]
    a,b=max(1,round(210*w/max(w,h))),max(1,round(210*h/max(w,h)))
    j,k=(224-a)//2,(224-b)//2
    out[k:k+b,j:j+a]=cv2.resize(obj,(a,b),interpolation=cv2.INTER_LINEAR)
    lo,hi=(np.percentile(np.nonzero(mask)[0],[1,99])+.5)/144
    bands=[r.mean() if r.size else 0 for r in np.array_split(mask[y:y+h,x:x+w],4)]
    return out,p,np.array([lo,hi,*bands])


@torch.inference_mode()
def run(start=0):
    import turn_input
    assert start in (0,30,60)
    original=turn_input.ANGLES
    cv2.setNumThreads(1)
    ids=np.load(OUT/'physical.npz')['ids']
    assert set(ids.ravel())==set(development_ids())
    try:
        turn_input.ANGLES=tuple(range(start,360,90))
        im,masks=load(ids.ravel())
    finally:
        turn_input.ANGLES=original
    with ThreadPoolExecutor(5) as pool:
        frames,p,v=map(np.stack,zip(*pool.map(process,zip(im.reshape(-1,144,192,3),masks.reshape(-1,144,192)))))
    valid=p[:,0,0]>0
    print('invalid',sum(~valid),'different',sum(valid!=np.load(OUT/'physical.npz')['valid']),flush=True)
    d=Dinov2Model.from_pretrained('models/dinov2-base',local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    parts=[]
    for i in range(0,len(frames),16):
        x=torch.from_numpy(frames[i:i+16]).cuda().permute(0,3,1,2).float()/255
        a=F.normalize(s((x-.5)/.5).pooler_output)
        b=F.normalize(d(tensor(x,[.485,.456,.406],[.229,.224,.225])).last_hidden_state[:,0])
        parts.append((b.cpu().numpy(),a.cpu().numpy()))
    low,sig=map(np.vstack,zip(*parts))
    name=f'native-image-{start}.npz' if start else 'native-image.npz'
    np.savez(OUT/name,start=start,low=low,sig=sig,p=p,v=v,valid=valid,ids=ids)


if __name__=='__main__':
    run()
