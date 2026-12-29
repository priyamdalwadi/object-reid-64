"""T-LESS pose and filename audit only. Run from CameraLab."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np

SHA='7262fdf0e9de09cf5d051ca108d860c7c5fd563ee58496751e970458c6897ba1'


def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    assert n.min()>1e-8
    return x/n


def degrees(cos):
    return np.degrees(np.arccos(np.clip(cos,-1,1)))


def block(i,j,g,c,callback=None):
    r=np.array([a['cam_R_m2c'] for a in g]).reshape(72,3,3)
    t=np.array([a['cam_t_m2c'] for a in g])
    assert np.allclose(r.transpose(0,2,1)@r,np.eye(3),atol=1e-5)
    assert np.allclose(np.linalg.det(r),1)
    def delta(k):
        return r.transpose(0,2,1)@np.roll(r,-k,axis=0)
    def error(k):
        return abs(degrees((np.trace(delta(k),axis1=1,axis2=2)-1)/2)-k*5)
    d=delta(18)
    a=d-d.transpose(0,2,1)
    axes=unit(a[:,[2,0,1],[1,2,0]])
    axis=unit(axes.mean(0))
    drift=degrees(axes@axis)
    elev=90-degrees(unit(-np.einsum('nji,nj->ni',r,t))@axis)
    q,h=error(18),error(36)
    assert len({(v['elev'],v['mode']) for v in c})==1
    if callback is not None and c[0]['mode']==0:
        callback(i,j,c[0]['elev'],q,h,drift,elev)
    return dict(obj=i,block=j,mode=c[0]['mode'],elevation=c[0]['elev'],
                quarter_max=q.max(),half_max=h.max(),axis_max=drift.max(),
                elevation_span=np.ptp(elev),failed=int(((q>1)|(h>1)|(drift>1)).sum()))


def audit(z,callback=None):
    names=set(z.namelist())
    assert len(names)==len(z.namelist())
    assert sum(k.endswith('/scene_gt.json') for k in names)==30
    for i in range(1,31):
        root=f'train_primesense/{i:06d}/'
        gt=json.loads(z.read(root+'scene_gt.json'))
        cam=json.loads(z.read(root+'scene_camera.json'))
        n=648 if i in (19,20) else 1296
        assert set(gt)==set(cam)==set(map(str,range(n)))
        rgb={k for k in names if k.startswith(root+'rgb/') and not k.endswith('/')}
        assert rgb=={root+f'rgb/{k:06d}.png' for k in range(n)}
        assert all(len(v)==1 and v[0]['obj_id']==i for v in gt.values())
        assert len({tuple(v['cam_K'][k] for k in [0,4]) for v in cam.values()})==1
        for j in range(n//72):
            keys=list(map(str,range(j*72,j*72+72)))
            yield block(i,j,[gt[k][0] for k in keys],[cam[k] for k in keys],callback)


def verified(callback=None):
    path=Path('tless_train_primesense.zip')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    assert h.hexdigest()==SHA
    with zipfile.ZipFile(path) as z:
        return list(audit(z,callback))


if __name__=='__main__':
    rows=verified()
    with Path('quarter_cache/tless-inventory.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(len(rows),sum(r['failed'] for r in rows))
    print({k:max(r[k] for r in rows) for k in list(rows[0])[4:]})
