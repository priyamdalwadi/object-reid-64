"""Generate local float32 patch features. Run from CameraLab."""
import csv
import io
import hashlib
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
from learned_features import fit_image, D2, Engine, ZIP, order, select, inputs


def samples(name):
    if name.startswith('train-'):
        with Path(__file__).with_name('local-training.csv').open() as f:
            for row in csv.DictReader(f):
                if row['dataset']==name[6:]:
                    raw = (Path('abo')/row['file']).read_bytes()
                    assert hashlib.sha256(raw).hexdigest()==row['sha']
                    yield raw
    elif name in ('chairs','sneakers'):
        data = inputs(Path('abo'),name)
        probes = [90,270] if name=='chairs' else [1,2,3,4]
        for p in data.values():
            yield p[0].read_bytes()
        for p in data.values():
            for i in probes:
                yield p[i].read_bytes()
    else:
        archive = Path('vehicles/nive-verified.zip')
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==ZIP
        with ZipFile(archive) as z:
            train,cal = select(z,False,False,300)
            test,held = select(z,True,False,300)
            assert not train&test
            if name=='vehicles':
                for path in cal+held:
                    yield z.read(path)
            else:
                assert name=='vehiclefit'
                for key in sorted(train,key=order)[600:]:
                    paths = sorted([p for p in z.namelist() if p.startswith(f'NiVe1303/train/{key}/') and p.endswith('.jpg')],key=order)
                    prefix = lambda p:p.split('/')[-1].split('_')[0]
                    chosen = paths[:12]
                    if len(set(map(prefix,chosen)))==1:
                        chosen[-1] = next(p for p in paths if prefix(p)!=prefix(chosen[0]))
                    for p in chosen:
                        yield z.read(p)


def run():
    engine = Engine()
    import torch
    from transformers import Dinov2Model
    folder = Path('models/dinov2-small')
    assert hashlib.sha256((folder/'model.safetensors').read_bytes()).hexdigest()==D2
    net = Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    out = Path('local_cache')
    out.mkdir(exist_ok=True)
    for name in ['vehiclefit','vehicles','chairs','sneakers','train-chairs','train-sneakers']:
        hashes,patch,globals_ = [],[],[]
        images = []
        def flush():
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(images)).cuda().float().permute(0,3,1,2)/255
                y = net(pixel_values=(x-engine.mean)/engine.std).last_hidden_state[:,1:]
                y = y.reshape(-1,8,2,8,2,384).mean((2,4))
                patch.append(y.cpu().numpy())
            images.clear()
        for raw in samples(name):
            hashes.append(hashlib.sha256(raw).hexdigest())
            if name.startswith('vehicle'):
                im = cv2.cvtColor(np.array(Image.open(io.BytesIO(raw)).convert('RGB')),cv2.COLOR_RGB2BGR)
            else:
                im = cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            if name.startswith('train-'):
                view = engine.extract(fit_image(im,192,144),np.ones((144,192),np.uint8))
                globals_.append(np.concatenate(view[:2]))
            images.append(fit_image(im,224,224)[:,:,::-1])
            if len(images)==16:
                flush()
        if images:
            flush()
        if not name.startswith('train-'):
            with np.load(Path('learned_cache')/(name+'.npz')) as z:
                assert hashes==z['sha'].tolist()
                globals_ = z['osnet'] if name.startswith('vehicle') else np.hstack([z['a'],z['b']])
        p = np.concatenate(patch)
        assert len(set(hashes))==len(p)==len(globals_) and np.isfinite(p).all()
        np.savez(out/(name+'.npz'),patch=p,global_x=np.asarray(globals_),sha=hashes)
        print(name,len(p),flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
