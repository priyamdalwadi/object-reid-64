"""Prepare physical CNN frames. Extra views for fitting identities only."""
import turn_input as source
from turn_input import cv2,np,development_ids
from quarter_final import ROOT


def split(old,i):
    test,learn,cal=np.roll(np.arange(420).reshape(3,140),-i,axis=0)
    refs=learn[old['valid'].reshape(-1,4)[learn].all(1)][:12]
    learn=np.setdiff1d(learn,refs)
    assert len(np.unique(np.concatenate([test,learn,cal,refs])))==420 and len(learn)==128
    return test,learn,cal,refs


def main():
    cv2.setNumThreads(1)
    old=np.load(ROOT/'physical.npz')
    ids=old['ids'].ravel()
    assert set(ids)==set(development_ids())
    fit=np.concatenate([split(old,i)[1] for i in range(3)])
    pixels=np.zeros((420,72,64,64,4),'u1')
    valid=np.zeros((420,72),bool)
    kernel=np.ones((3,3),'u1')
    original=source.ANGLES
    for group,angles in [(np.arange(420),range(0,360,90)),(fit,[i for i in range(0,360,5) if i%90])]:
        try:
            source.ANGLES=tuple(angles)
            images,masks=source.load(ids[group])
        finally:
            source.ANGLES=original
        for j,g in enumerate(group):
            for k,a in enumerate(angles):
                m=masks[j,k]
                valid[g,a//5]=cv2.erode(m,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).sum()>=8
                rgb=images[j,k,:,:,::-1]*m[:,:,None]
                pixels[g,a//5]=cv2.resize(np.dstack([rgb,m*255]),(64,64),interpolation=cv2.INTER_AREA)
        print(len(group),len(angles),flush=True)
    assert np.array_equal(valid[:,::18].ravel(),np.load(ROOT/'native-image.npz')['valid'])
    np.savez(ROOT/'cnn-frames.npz',ids=ids,valid=valid,pixels=pixels)


if __name__=='__main__':
    main()
