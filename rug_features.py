"""From CameraLab. Only fit and calibration on invocation."""
from rug_fetch import pinned,BASE,sha
from opposite_extract import (Path,ROOT,digest,extract,torch,cv2,np,Dinov2Model,SiglipVisionModel,F,HASH)
from quarter_final import read
from probe_offset_extract import extract as size
from calibration import save
from time import perf_counter


def records(role):
    rows=pinned(BASE/'rug-manifest.csv','1f4718d5fb684b26b2931e53e6f7eda734f7134b064ee36e030bc88558951670')
    rows=[r for r in rows if r['role']==role]
    ids=[r['spin'] for r in rows[::8]]
    assert len(ids)==len(set(ids))==dict(fit=48,cal=40,blind=57)[role]
    assert [(r['spin'],int(r['degrees'])) for r in rows]==[(k,a) for k in ids for a in range(0,360,45)]
    return rows


def views(r):
    p=Path('abo')/r['file']
    assert digest(p)==r['sha256']
    im=cv2.imread(str(p))
    return crops(im)


def crops(im):
    mask=(im.min(2)<235).astype('uint8')
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return [im,im],2
    largest=max(map(cv2.contourArea,contours) )
    hull=cv2.convexHull(np.vstack([c for c in contours if cv2.contourArea(c)>=largest*.01]))
    x,y,w,h=cv2.boundingRect(hull)
    box=im[y:y+h,x:x+w]
    if cv2.contourArea(hull)<mask.size*.015:
        return [im,im],2
    for fraction in [.01,.02,.03,.04,.05]:
        corners=cv2.approxPolyDP(hull,fraction*cv2.arcLength(hull,True),True)
        if len(corners)!=4 or not cv2.isContourConvex(corners):
            continue
        if cv2.contourArea(corners)<.85*cv2.contourArea(hull):
            continue
        a=corners.reshape(4,2).astype('f')
        if cv2.contourArea(a,oriented=True)<0:
            a=a[::-1].copy()
        if np.linalg.norm(a-np.roll(a,1,axis=0),axis=1).min()<10:
            continue
        mat=cv2.getPerspectiveTransform(a,np.float32([[0,0],[447,0],[447,447],[0,447]]))
        if not np.isfinite(mat).all() or np.linalg.cond(mat)>1e8:
            continue
        return [box,cv2.warpPerspective(im,mat,(448,448),borderMode=cv2.BORDER_REPLICATE)],0
    return [box,box],1


@torch.inference_mode()
def encode(roles,source=records,prepare=views):
    cv2.setNumThreads(1)
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    log=[]
    for role in roles:
        items=source(role)
        start=perf_counter()
        parts=[]
        status=[]
        for i in range(0,len(items),4):
            screens=[]
            for r in items[i:i+4]:
                pair,state=prepare(r)
                screens.extend(cv2.resize(x,(224,224),interpolation=cv2.INTER_AREA) for x in pair)
                status.append(state)
            grid=np.stack([cv2.cvtColor(x,cv2.COLOR_BGR2LAB)[8:-8,8:-8].reshape(4,52,4,52,3).mean((1,3))
                           for x in screens])
            x=torch.from_numpy(np.stack(screens)[:,:,:,::-1].copy()).cuda().permute(0,3,1,2).float()/255
            x=torch.cat([x.rot90(k,(2,3)) for k in range(4)])
            def avg(z):
                return F.normalize(F.normalize(z).reshape(4,len(screens),-1).mean(0)).cpu().numpy()
            parts.append((avg(d((x-mean)/std).last_hidden_state[:,0]),avg(s((x-.5)/.5).pooler_output),grid))
        elapsed=perf_counter()-start
        values=dict(zip(['low','sig','grid'],map(np.vstack,zip(*parts))))
        np.savez(ROOT/('rug-plane-'+role+'.npz'),**{k:v.reshape(len(items),2,*v.shape[1:]) for k,v in values.items()},
                 sha=[r['sha256'] for r in items])
        if source is not records:
            a=np.array(status)
            log.append(dict(domain=role,n=len(a),box=(a==1).sum(),full=(a==2).sum(),seconds=elapsed))
            save(ROOT/('rug-plane-extract-'+roles[0]+'.csv'),log)
            print(role,elapsed,flush=True)
            continue
        for i in range(8):
            a=np.array(status[i::8])
            log.append(dict(role=role,angle=i*45,n=len(a),box=(a==1).sum(),full=(a==2).sum(),
                            role_seconds=elapsed))
        print(role,elapsed,flush=True)
    save(ROOT/('rug-plane-extract-'+roles[0]+'.csv'),log)


if __name__=='__main__':
    encode(['fit','cal'])
    rows=records('cal')
    extract(rows,'rug-baseline-cal',allow_same_spin=True)
    wh=np.stack(list(map(size,rows)))
    np.save(ROOT/'rug-cal-size.npy',wh)
