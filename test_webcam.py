"""Camera-free verification. No real VideoCapture calls or user frames."""
import json,tempfile
from pathlib import Path
import numpy as np
import cv2
from threadpoolctl import threadpool_limits

def forbidden(*args,**kwargs):
    raise AssertionError('Physical camera disabled for testing')

cv2.VideoCapture=forbidden
from camera_core import Engine,decide,center,segment,T
from webcam import App,tk

class FakeEngine:
    def extract(self,im,mask):return None
    def pack(self,views):
        assert len(views)==4
        return np.zeros(64,dtype='uint8')
    def compare(self,v,gallery):
        assert len(gallery)==2
        return np.array([.6,.5])

class FakeCamera:
    released=False
    def __init__(self,index):
        self.active=index==0
        self.frame=np.zeros((144,192,3),np.uint8)
    def isOpened(self):return self.active
    def read(self):return True,self.frame.copy()
    def release(self):self.released=True

def gui():
    assert decide([.6,.6])==decide([.12,.21])=='Unknown'
    assert decide([T,0])=='A' and decide([0,T])=='B'
    bg=np.zeros((144,192,3),np.uint8)
    im=bg.copy()
    im[30:100,60:120]=200
    assert segment(bg,bg)[1] and not segment(im,bg)[1]
    assert segment(np.roll(im,-60,axis=1),bg)[1]
    assert np.array_equal(center(im),im)
    with tempfile.TemporaryDirectory() as tmp:
        root=tk.Tk()
        root.withdraw()
        app=App(root,tmp,FakeCamera)
        assert app.cam is None
        app.engine=FakeEngine()
        app.device.current(1)
        app.open()
        assert app.cam is None and not list(Path(tmp).iterdir())
        app.device.current(0)
        app.open()
        camera=app.cam
        session=app.session
        app.cancel()
        assert camera.released and not json.loads((session.folder/'summary.json').read_text())['completed']
        app.open()
        bad=app.cam
        bad.read=lambda:(False,None)
        for i in range(20):app.preview()
        assert bad.released and app.cam is None
        app.open()
        camera=app.cam
        session=app.session
        for i in range(20):
            assert session.index==i
            if i==1:
                app.preview()
                app.last=0
                app.take()
                assert session.index==1 and session.rows[-1]['invalid']
            camera.frame=bg if session.task[0]=='empty' else im
            app.preview()
            app.last=0
            app.space(None)
            if i==1:
                app.preview()
                app.last=0
                app.space(None)
                assert session.index==2
            app.release_key(None)
        assert app.cam is None and camera.released
        report=json.loads((session.folder/'summary.json').read_text())
        assert report['completed'] and report['valid_tests']==9
        assert report['false_accepts']==3 and report['direct_crossings']==6
        assert report['wrong_id']==3 and report['invalid_attempts']==1
        assert sorted(p.name for p in session.folder.iterdir())==['summary.json','trials.csv']
        app.close()
    print('PASS: masks, ties, no device, cancel, read failures, simulated 20 captures, invalid retry and output counts')

def archived():
    from validate41 import NEW,records,matcher,measurements,features,ROOT
    from rgb30 import selected
    ids=[449,788,294]
    indices=[NEW.index(i) for i in ids]
    c=measurements(np.load(ROOT/'cue41.npy')[indices],'top')
    q,h,r,blank,_=records(ids,c)
    s=next(m for d,m in matcher(q,h,r,c,blank) if d==160)
    a,b=features(ids)[:2]
    engine=Engine()
    def cached(i,j):return a[i,j],b[i,j],h[i,j],c[i,j]
    offsets=[0,4,10,14]
    delta=0
    for j in range(72):
        gallery=[engine.pack([cached(i,(j+k)%72) for k in offsets]) for i in range(2)]
        assert np.array_equal(np.stack(gallery),r[:2,j])
        for i in range(3):
            got=engine.compare(cached(i,(j+32)%72),gallery)
            expected=s[j,i,:2]
            delta=max(delta,float(abs(got-expected).max()))
            assert decide(got)==decide(expected)
    assert delta<1e-6,delta
    print('PASS: 144 cached records identical, 216 decisions, max score difference',delta,flush=True)
    masks=dict(selected(ROOT/'aloi_mask4.tar',ids))
    images=dict(selected(ROOT/'aloi_red4_view.tar',ids))
    def raw(i,k):
        key=(ids[i],k)
        v=engine.extract(images[key],masks[key])
        ref=cached(i,k)
        assert min(float(v[n]@ref[n]) for n in (0,1))>.999
        assert all(np.allclose(v[n],ref[n]) for n in (2,3))
        return v
    gallery=[engine.pack([raw(i,k) for k in offsets]) for i in range(2)]
    for i in range(3):
        got=engine.compare(raw(i,32),gallery)
        print(ids[i],decide(got),'score drift',float(abs(got-s[0,i,:2]).max()))
        assert decide(got)==decide(s[0,i,:2])
    print('PASS: 11 raw archived frames through GPU, all three decisions match')

if __name__=='__main__':
    gui()
    with threadpool_limits(1):archived()
