"""Camera-free paired pilot checks. Run as an isolated script."""
from test_webcam import FakeCamera,FakeEngine,gui
from webcam_compare import CompareApp,tk
from compare_camera import Detector,ARMS
from pathlib import Path
import numpy as np
import tempfile,json,csv

class Stub(FakeEngine):
    calls=0
    def fronts(self,im,bg):
        self.calls+=1
        valid=(np.ones(im.shape[:2],dtype='uint8'),'',1.)
        missing=(None,'miss',1.)
        return dict(background=missing if self.calls==1 else valid,box=valid,mask=missing),'bottle',.8
    def extract(self,im,mask):return 1

def run():
    gui()
    with tempfile.TemporaryDirectory() as tmp:
        try:Detector(Path(tmp)/'missing.pt')
        except RuntimeError as e:assert 'weights missing' in str(e)
        else:raise AssertionError
        root=tk.Tk()
        root.withdraw()
        app=CompareApp(root,tmp,FakeCamera)
        app.engine=Stub()
        app.open()
        cam=app.cam
        app.cancel()
        assert cam.released
        engine=Stub()
        app.engine=engine
        app.open()
        session=app.session
        camera=app.cam
        for i in range(20):
            app.preview()
            app.last=0
            app.take()
            assert session.index==i+1
        assert engine.calls==17 and camera.released
        assert set(session.gallery['background'])=={'B'}
        assert set(session.gallery['box'])=={'A','B'}
        assert session.gallery['mask']=={}
        assert all(x.nbytes==64 for d in session.gallery.values() for x in d.values())
        assert all(not pending for pending in session.pending.values())
        m=json.loads((session.folder/'summary.json').read_text())['results']
        assert m['mask']['unfamiliar_scored']==m['mask']['rejected_unfamiliar']==0
        assert m['background']['known_scored']==0
        assert m['box']['known_scored']==6 and m['box']['direct_crossings']==6
        assert m['box']['joint_known']==0 and m['box']['false_accepts']==3
        with (session.folder/'trials.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==60 and len({r['time'] for r in rows})<=20
        assert {p.name for p in session.folder.iterdir()}=={'trials.csv','summary.json'}
        app.close()
    print('PASS: paired UI, one inference, partial gallery, no detection, no fallback and 64-byte payloads')

if __name__=='__main__':run()
