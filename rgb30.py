"""Preprocess only selected ALOI identities. Can start while curl is receiving the tar."""
from prepare27 import ORDER
from aloi import ROOT,embeddings,threadpool_limits
import numpy as np
import cv2,tarfile,time,hashlib

def selected(path,ids):
    want={f'{i}_r{d}.png':(i,d//5) for i in ids for d in range(0,360,5)}
    def read_block(stream,n):
        data=stream.read(n)
        while len(data)<n:
            if path.name!='aloi_red4_view.tar' or path.stat().st_size>=1913379328:
                raise EOFError(path)
            time.sleep(1)
            data+=stream.read(n-len(data))
        return data
    with path.open('rb') as stream:
        while want:
            head=read_block(stream,512)
            assert any(head),len(want)
            info=tarfile.TarInfo.frombuf(head,'utf-8','strict')
            key=info.name.split('/')[-1]
            if path.name=='aloi_mask4.tar':
                key=key.replace('_c1.png','_r0.png')
            size=(info.size+511)//512*512
            if key not in want:
                stream.seek(size,1)
                continue
            data=read_block(stream,size)[:info.size]
            flag=0 if path.name=='aloi_mask4.tar' else 1
            yield want.pop(key),cv2.imdecode(np.frombuffer(data,np.uint8),flag)

from camera_features import preprocess

def cache(i):
    return ROOT/f'rgb30-{i}.npz'

def prepare(ids):
    todo=[i for i in ids if not cache(i).exists()]
    masks=dict(selected(ROOT/'aloi_mask4.tar',todo))
    pending={}
    ready=[]
    def flush():
        pix=np.array([[v[0] for v in pending[i]] for i in ready])
        a,b=embeddings(pix)
        for i,x,y in zip(ready,a,b):
            _,h,f,blank,hashes=zip(*pending.pop(i))
            np.savez(cache(i),x=x,y=y,h=h,fallback=f,blank=blank,hashes=hashes)
        ready.clear()
        print('Remaining',sum(not cache(i).exists() for i in ids),flush=True)
    for (i,j),im in selected(ROOT/'aloi_red4_view.tar',todo):
        assert im.shape==(144,192,3)
        row=pending.setdefault(i,[None]*72)
        row[j]=(*preprocess(im,masks.pop((i,j))),hashlib.sha256(im).hexdigest())
        if all(v is not None for v in row):
            ready.append(i)
        if len(ready)==20: flush()
    if ready: flush()
    assert not pending and not masks
    seen=set()
    for i in ids:
        with np.load(cache(i)) as f:
            seen.update(f['hashes'].tolist())
    assert len(seen)==len(ids)*72

if __name__=='__main__':
    with threadpool_limits(1): prepare(ORDER)
