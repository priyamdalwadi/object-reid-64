import turn_input as source
from turn_extract import torch,cv2,crop,np,F,tensor,OUT,Dinov2Model,SiglipVisionModel
from pathlib import Path


def appearance(im,mask):
    rgb,_,lab,fail=crop(np.where(mask[:,:,None]>0,im,255))
    y,x=np.nonzero(mask)
    geo=np.zeros(4,dtype='u1')
    if len(x):
        w=np.ptp(x)+1
        geo[:2]=np.rint(np.percentile(y,[1,99])*254/143)+1
        geo[2:]=np.rint([w,len(x)/w/(np.ptp(y)+1)*254+1])
    return rgb,lab,geo,fail


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    ids=np.loadtxt(Path(__file__).with_name('quartets.csv'),skiprows=1,delimiter=',',usecols=[1,2,3,4],dtype=int).ravel()
    source.ANGLES=tuple(range(0,360,30))
    ims,ms=source.load(ids)
    d=Dinov2Model.from_pretrained('models/dinov2-base',local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    frames=ims.reshape(-1,144,192,3)
    masks=ms.reshape(-1,144,192)
    parts=[]
    for i in range(0,len(frames),24):
        rgb,lab,geo,fail=map(np.stack,zip(*(appearance(a,b) for a,b in zip(frames[i:i+24],masks[i:i+24]))))
        x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
        a=F.normalize(s((x-.5)/.5).pooler_output)
        b=F.normalize(d(tensor(x,[.485,.456,.406],[.229,.224,.225])).last_hidden_state[:,0])
        parts.append((b.cpu().numpy(),a.cpu().numpy(),lab,geo,fail[:,None]))
        if i%600==0:
            print(i,flush=True)
    data={k:v.reshape(-1,12,v.shape[1]) for k,v in zip(['low','sig','lab','geo','fail'],map(np.vstack,zip(*parts)))}
    print('fallback',data['fail'].sum())
    np.savez(OUT/'stability.npz',**data)


if __name__=='__main__':
    run()
