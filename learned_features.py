"""Local feature extraction only. Caches are experimental scratch, never gallery inputs after packing."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import io
import sys
import numpy as np
import cv2
from PIL import Image
import onnxruntime as rt
from threadpoolctl import threadpool_limits
from vehicle_nive import ZIP, MODEL, Engine, select, order, unit
from abo_replay import inputs

D2 = 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'
COIL = 'fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7'


def fit_image(im,w,h):
    a,b = im.shape[:2]
    scale = min(w/b,h/a)
    x,y = max(1,round(b*scale)),max(1,round(a*scale))
    canvas = np.full((h,w,3),255,np.uint8)
    i,j = (h-y)//2,(w-x)//2
    canvas[i:i+y,j:j+x] = cv2.resize(im,(x,y),interpolation=cv2.INTER_AREA)
    return canvas


def build(out):
    engine = Engine()
    import torch
    from transformers import Dinov2Model
    folder = Path('models/dinov2-small')
    assert hashlib.sha256((folder/'model.safetensors').read_bytes()).hexdigest()==D2
    d2 = Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    root = Path('vehicles')
    assert hashlib.sha384((root/'vehicle.onnx').read_bytes()).hexdigest()==MODEL
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    session = rt.InferenceSession(str(root/'vehicle.onnx'),opts,providers=['CPUExecutionProvider'])
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)

    def batch(name,items,groups,labels,vehicle=False):
        seen,views,tokens,osnet = [],[],[],[]
        for start in range(0,len(items),16):
            images = []
            for raw in items[start:start+16]:
                seen.append(hashlib.sha256(raw).hexdigest())
                if vehicle:
                    rgb = Image.open(io.BytesIO(raw)).convert('RGB')
                    x = np.asarray(rgb.resize((208,208),Image.Resampling.BILINEAR),dtype='f')
                    osnet.append(session.run(['output'],{'input':x.transpose(2,0,1)[None]})[0].reshape(512))
                    im = cv2.cvtColor(np.array(rgb),cv2.COLOR_RGB2BGR)
                else:
                    im = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                images.append(fit_image(im,224,224)[:,:,::-1])
                views.append(engine.extract(fit_image(im,192,144),np.ones((144,192),np.uint8)))
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(images)).cuda().float().permute(0,3,1,2)/255
                y = d2(pixel_values=(x-engine.mean)/engine.std).last_hidden_state
                assert y.shape[1:]==(257,384)
                tokens.append(torch.cat((y[:,0],y[:,1:].mean(1)),dim=1).cpu().numpy())
            if start%320==0:
                print(name,start,len(items),flush=True)
        a,b,h,c = map(np.stack,zip(*views))
        u,v = np.split(np.vstack(tokens),2,axis=1)
        np.savez(out/(name+'.npz'),a=a,b=b,h=h,c=c,d2=unit(np.hstack([unit(u),unit(v)])),
                 osnet=np.asarray(osnet),groups=groups,labels=labels,sha=seen)
        print(name,'saved, duplicate files',len(seen)-len(set(seen)),flush=True)
        return set(seen)

    for ds,probes in [('chairs',[90,270]),('sneakers',[1,2,3,4])]:
        data = inputs(Path('abo'),ds)
        paths = [p[0] for p in data.values()]+[p[i] for p in data.values() for i in probes]
        batch(ds,[p.read_bytes() for p in paths],list(data),[])
    coil = Path('../rewind-lab/features/coil-100.zip')
    assert hashlib.sha256(coil.read_bytes()).hexdigest()==COIL
    with ZipFile(coil) as z:
        items = [z.read(f'coil-100/obj{i}__{j}.png') for i in range(1,101) for j in range(0,360,30)]
        batch('coil',items,np.repeat(np.arange(100),12),np.tile(np.arange(12),100))
    archive = root/'nive-verified.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==ZIP
    with ZipFile(archive) as z:
        train,cal = select(z,False,False,300)
        test,held = select(z,True,False,300)
        assert train.isdisjoint(test)
        ids = sorted(train,key=order)[600:]
        def prefix(p):
            return p.split('/')[-1].split('_')[0]
        fit = []
        for k in ids:
            paths = sorted([p for p in z.namelist() if p.startswith(f'NiVe1303/train/{k}/') and p.endswith('.jpg')],key=order)
            chosen = paths[:12]
            if len(set(map(prefix,chosen)))==1:
                chosen[-1] = next(p for p in paths if prefix(p)!=prefix(chosen[0]))
            fit.extend(chosen)
        assert len(fit)==1236 and not set(ids)&{p.split('/')[-2] for p in cal+held}
        batch('vehiclefit',list(map(z.read,fit)),np.repeat(ids,12),list(map(prefix,fit)),True)
        batch('vehicles',list(map(z.read,cal+held)),[],[],True)


if __name__=='__main__':
    with threadpool_limits(1):
        build(Path(sys.argv[1]))
