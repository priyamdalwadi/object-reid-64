"""From CameraLab. Matched upright features, no synthetic trials."""
from rug_domain_extract import panel,views,CATS,verify,threadpool_limits
from rug_features import ROOT,Path,torch,cv2,np,Dinov2Model,SiglipVisionModel,F,save,perf_counter


@torch.inference_mode()
def encode():
    cv2.setNumThreads(1)
    d=Dinov2Model.from_pretrained(Path('models/dinov2-base'),local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    log=[]
    for cat in CATS:
        items=panel(cat)
        start=perf_counter()
        low,sig=[],[]
        for i in range(0,len(items),32):
            screens=[cv2.resize(views(r)[0][0],(224,224),interpolation=cv2.INTER_AREA) for r in items[i:i+32]]
            x=torch.from_numpy(np.stack(screens)[:,:,:,::-1].copy()).cuda().permute(0,3,1,2).float()/255
            low.append(F.normalize(d((x-mean)/std).last_hidden_state[:,0]).cpu().numpy())
            sig.append(F.normalize(s((x-.5)/.5).pooler_output).cpu().numpy())
        log.append(dict(category=cat,n=len(items),seconds=perf_counter()-start))
        np.savez(ROOT/('upright-'+cat+'.npz'),low=np.vstack(low),sig=np.vstack(sig),sha=[r['sha256'] for r in items])
        print(log[-1],flush=True)
    save(ROOT/'upright-extract.csv',log)


if __name__=='__main__':
    with threadpool_limits(1):
        verify()
        encode()
