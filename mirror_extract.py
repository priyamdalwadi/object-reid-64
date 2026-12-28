from tokens_extract import (items,records,cv2,Path,digest,BASE,csv,np,ROOT,
                            torch,F,HASH,Dinov2Model)
from quarter_extract import SiglipVisionModel
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


from quarter_extract import crop


def image(r):
    path=Path('abo')/r['file']
    assert digest(path)==r['sha256']
    rgb,_,_,fallback=crop(cv2.imread(str(path)))
    return rgb,int(fallback)


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    cache={}
    seen=set()
    start=perf_counter()
    with ThreadPoolExecutor(5) as pool:
        for i,(g,rr) in enumerate(zip(items(),records(),strict=True)):
            rows=[r for obj in g for r in obj]+rr[-48:]
            for j,r in enumerate(rows):
                assert int(r['degrees'])==90*(j%4)
                assert r['spin']==rows[j-j%4]['spin']
                assert r['sha256'] not in seen
                seen.add(r['sha256'])
            jobs=[pool.submit(image,r) for r in rows]
            parts=[]
            for k in range(0,len(rows),16):
                rgb,fb=map(np.stack,zip(*(f.result() for f in jobs[k:k+16])))
                x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2).flip(3)
                sig=F.normalize(s((x-.5)/.5).pooler_output)
                low=F.normalize(d((x-mean)/std).last_hidden_state[:,0])
                parts.append((low.cpu().numpy(),sig.cpu().numpy(),fb))
            for key,v in zip(['low','sig','fallback'],zip(*parts)):
                cache[key+str(i)]=np.concatenate(v)
            print(i,len(seen),cache['fallback'+str(i)].sum(),round(perf_counter()-start,2),flush=True)
    assert len(seen)==4668
    np.savez(ROOT/'mirror-input.npz',**cache)


if __name__=='__main__':
    run()
