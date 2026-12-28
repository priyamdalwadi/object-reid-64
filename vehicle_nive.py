"""Run from CameraLab with NiVe1303 v1 and Open Model Zoo vehicle-reid-0001."""
from collections import defaultdict
import hashlib
import io
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import onnxruntime as rt
from PIL import Image
from threadpoolctl import threadpool_limits
from camera_core import Engine
from calibration import floor_for, save

ZIP = '98b98075cff50055a7577d64633eeb6f21678deba12e79d6bf198c73a507c954'
MODEL = '0515ce72f653c39780d5b87dfed7255d396dd2b1e8b6e91fbaacdfad1da189166343157273c02f3b0fede3050ef7abb7'


def order(key):
    return hashlib.sha256(key.encode()).digest()


def select(z, test):
    def index(part):
        groups = defaultdict(list)
        for p in z.namelist():
            if p.startswith('NiVe1303/'+part+'/') and p.endswith('.jpg'):
                groups[p.split('/')[-2]].append(p)
        return groups
    def camera(p):
        return p.split('/')[-1].split('_')[0]
    g = index('test/gallery' if test else 'train')
    q = index('test/query') if test else g
    assert g.keys()==q.keys() and len(g)==(600 if test else 703)
    pairs = []
    for key in sorted(q,key=order):
        pair = next(((a,b) for a in sorted(q[key],key=order)
                     for b in sorted(g[key],key=order) if camera(a)!=camera(b)),None)
        if pair:
            pairs.append(pair)
    assert len(pairs)==len(g)
    return set(g), [b for a,b in pairs[:300]]+[a for a,b in pairs[:600]]


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def hash_scores(x):
    proj = np.random.default_rng(2026).normal(size=(x.shape[1],512)).astype('f')
    codes = np.packbits(x@proj>=0,axis=1)
    assert codes[:300].nbytes==300*64
    signs = np.unpackbits(codes,axis=1).astype('f')*2-1
    return (signs[300:]@signs[:300].T - 512)/2


def extract(engine,session,z,paths):
    osnet,visual,records,scores = [],[],[],[]
    for j,p in enumerate(paths):
        rgb = Image.open(io.BytesIO(z.read(p))).convert('RGB')
        x = np.asarray(rgb.resize((208,208),Image.Resampling.BILINEAR),dtype='f')
        osnet.append(session.run(['output'],{'input':x.transpose(2,0,1)[None]})[0].reshape(512))
        bgr = cv2.cvtColor(np.array(rgb),cv2.COLOR_RGB2BGR)
        assert bgr.shape[:2]==(256,256)
        frame = np.full((144,192,3),255,np.uint8)
        frame[:,24:168] = cv2.resize(bgr,(144,144),interpolation=cv2.INTER_AREA)
        view = engine.extract(frame,np.ones((144,192),np.uint8))
        visual.append(np.concatenate(view[:2]))
        if j<300:
            records.append(engine.pack([view]*4))
        else:
            scores.append(engine.compare(view,records))
        if (j+1)%300==0:
            print('Processed',j+1,flush=True)
    assert np.stack(records).nbytes==300*64
    x = unit(np.stack(osnet).astype('f'))
    assert x[:300].nbytes==300*2048
    return {'original':np.stack(scores),'DINO-SigLIP-LSH':hash_scores(np.stack(visual)),
            'OSNet-LSH':hash_scores(x),'OSNet-float':x[300:]@x[:300].T}


def evaluate(name,s,cutoff=None):
    s = s.astype(float)
    assert s.shape==(600,300) and np.isfinite(s).all()
    known = s[:300]
    pairs = s[np.arange(600)[:,None]!=np.arange(300)]
    top = s.max(1)
    if cutoff is None:
        cutoff = max(floor_for(top[300:],300),floor_for(pairs,len(pairs)))
    unique = (s==top[:,None]).sum(1)==1
    correct = unique[:300] & (known.argmax(1)==np.arange(300))
    accepted = unique & (top>=cutoff)
    return dict(method=name,record_bytes=2048 if name=='OSNet-float' else 64,
                cutoff=cutoff,known=300,rank1=correct.sum(),
                known_ties=(~unique[:300]).sum(),correct=(correct&accepted[:300]).sum(),
                wrong=(~correct&accepted[:300]).sum(),unknown=300,
                false_accept=accepted[300:].sum(),pairs=len(pairs),
                false_pairs=(pairs>=cutoff).sum())


def run(root):
    archive = root/'nive-verified.zip'
    network = root/'vehicle.onnx'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==ZIP
    assert hashlib.sha384(network.read_bytes()).hexdigest()==MODEL
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    session = rt.InferenceSession(str(network),opts,providers=['CPUExecutionProvider'])
    engine = Engine()
    with zipfile.ZipFile(archive) as z:
        train,cal = select(z,False)
        test,held = select(z,True)
        assert train.isdisjoint(test)
        assert len({hashlib.sha256(z.read(p)).digest() for p in cal+held})==1800
        cuts = {}
        for stage,paths in [('train',cal),('test',held)]:
            rows = []
            for name,s in extract(engine,session,z,paths).items():
                row = evaluate(name,s,cuts.get(name))
                if stage=='train':
                    assert row['false_accept']<3 and row['false_pairs']*100<row['pairs']
                    cuts[name] = row['cutoff']
                rows.append(row)
                print(stage,name,row['rank1'],row['correct'],row['false_accept'],flush=True)
            save(root/('vehicle-'+stage+'.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run(Path(sys.argv[1]))
