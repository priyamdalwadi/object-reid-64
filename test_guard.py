"""Camera-free layout and decision checks. No model weights required."""
import numpy as np
from unittest.mock import patch
from camera_core import Engine, ANGLES
from compare_camera import GuardEngine, Comparison, ARMS

def run():
    engine=object.__new__(GuardEngine)
    engine.proj=[np.eye(256),np.eye(128)]
    engine.refs=[]
    def view(gray):
        return ((np.ones(256),np.ones(128),np.ones(16)/16,np.array([.1,.2])),
                np.ones(16)/16,np.full(2,gray))
    comp=Comparison(engine)
    fronts={a:(np.ones((2,2)),'',0.) for a in ARMS}
    def step(task,gray):
        with patch.object(engine,'extract',return_value=view(gray)):
            return comp.process(1,task,None,fronts,'',None)
    for label in 'AB':
        for angle in ANGLES:
            step(('enroll','room',label,angle),200 if label=='A' else 40)
    for g in comp.gallery.values():
        assert g['A'].nbytes==g['B'].nbytes==64
        assert list(g['A'][56:60])==[200]*4
    with patch.object(Engine,'compare',return_value=np.array([.71,.62])):
        for level,expected in [(200,'A'),(100,'A'),(99,'Unknown'),(40,'Unknown')]:
            rows=step(('test','room','C',160),level)
            assert all(r['prediction']==expected and r['brightness_veto']==int(level<100) for r in rows)
    with patch.object(Engine,'compare',return_value=np.array([.62,.71])):
        for level,expected in [(85,'B'),(86,'Unknown'),(255,'Unknown')]:
            assert all(r['prediction']==expected for r in step(('test','room','C',160),level))
    print('PASS: 64 bytes, bounds, strict thresholds, veto logging, no runner-up')

if __name__=='__main__':
    run()
