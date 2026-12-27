"""Cache inputs per disjoint group, without inspecting test scores."""
from pathlib import Path
import random
import hashlib
import numpy as np
import aloi

ORDER=random.Random(27).sample(sorted(set(range(1,1001))-set(aloi.IDS)),160)
assert len(set(ORDER))==160 and not set(ORDER).intersection(aloi.IDS)

def filename(i):
    return Path(f'features/transfer27-{i}.npz')

def prepare():
    seen=set()
    for i in range(8):
        ids=ORDER[20*i:20*i+20]
        path=filename(i)
        if not path.exists():
            old=aloi.IDS
            try:
                aloi.IDS=ids
                raw=aloi.read('aloi_grey_red4_view.tar')
                masks=aloi.read('aloi_mask4.tar')
                assert raw.shape==masks.shape==(20,72,144,192)
                fallback=~((raw>10)&(masks>0)).any((2,3))
                warnings=sum(not m.any() or im[m>0].mean()<=im[m==0].mean()
                             for im,m in zip(raw[:,0],masks[:,0]))
                for r,c in zip(*np.where(fallback)):
                    masks[r,c]=raw[r,c]>10 if raw[r,c].max()>10 else 1
                pix=np.array([[aloi.crop(x,m) for x,m in zip(row,mask)] for row,mask in zip(raw,masks)])
                hashes=np.array([hashlib.sha256(im).hexdigest() for row in raw for im in row])
                assert len(set(hashes))==1440
            finally:
                aloi.IDS=old
            blank=pix.max((2,3))<=10
            x,y=aloi.embeddings(pix)
            h=np.array([[aloi.appearance(im) if im.max()>10 else np.full((2,8),1/8) for im in row] for row in pix])
            assert np.isfinite(h).all()
            np.savez(path,ids=ids,x=x,y=y,h=h,hashes=hashes,blank=blank,fallback=fallback,warnings=warnings)
        with np.load(path) as d:
            assert d['ids'].tolist()==ids
            keys=set(d['hashes'].tolist())
            assert not seen.intersection(keys)
            seen.update(keys)
        print('Ready',i,flush=True)

if __name__=='__main__':
    with aloi.threadpool_limits(1):
        prepare()
