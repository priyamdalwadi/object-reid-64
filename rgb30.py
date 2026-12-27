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

def preprocess(img,mask):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    m=mask>0
    fallback=not (m&(gray>10)).any()
    if fallback:
        m=gray>10 if gray.max()>10 else np.ones_like(m)
    rows,cols=np.where(m)
    part=np.where(m[:,:,None],img,0)[rows.min():rows.max()+1,cols.min():cols.max()+1]
    h,w=part.shape[:2]
    n=max(h,w)
    canvas=np.zeros((n,n,3),np.uint8)
    a,b=(n-h)//2,(n-w)//2
    canvas[a:a+h,b:b+w]=part
    x=cv2.resize(canvas,(128,128),interpolation=cv2.INTER_LINEAR)
    y=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    rgb=cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
    good=y>10
    if not good.any():
        return rgb,np.full((3,16),1/16),fallback,True
    ab=cv2.cvtColor(x,cv2.COLOR_BGR2LAB)[good,1:].astype(int)-128
    norm=rgb[good]/rgb[good].sum(1,keepdims=True)
    hue,sat,_=cv2.cvtColor(x,cv2.COLOR_BGR2HSV)[good].T
    def joint(v,bins):
        i,j=np.digitize(v[:,:2],bins).T
        return 4*i+j
    labels=[joint(ab,[-20,0,20]),joint(norm,[.26,.33,.40]),np.where(sat<50,12+y[good]//64,hue//15)]
    return rgb,np.array([np.bincount(k,minlength=16)/len(k) for k in labels]),fallback,False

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
