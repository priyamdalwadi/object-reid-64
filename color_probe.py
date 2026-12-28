"""Run from a directory containing the live models and banks."""
import sys
import csv
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from rgb30 import selected
from camera_core import Engine, decide, ANGLES
from light64 import extract, pack, compare, MODES

HERE = Path(__file__).resolve().parent

def paint(im, palette, gain):
    s = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:,:,None]/255.
    if palette == 'rgb':
        x = im
    elif palette in ('white','dark'):
        x = np.repeat(165+55*s if palette == 'white' else 25+30*s, 3, axis=2)
    else:
        x = (.7+.3*s)*np.array((45,75,175) if palette=='red' else (175,100,76))
    return np.clip(np.rint(x*gain),0,255).astype('uint8')

def run(root, second=False):
    modes = ('original','compact','light','guard') if second else MODES
    prefix = 'guard' if second else 'color'
    n = 36 if second else 24
    ordered = (HERE/'review-41.md').read_text().split()[3:]
    ids = list(map(int, ordered[24:60] if second else ordered[:24]))
    assert len(set(ids))==n
    def read(name):
        return {(i,j*5):x for (i,j),x in selected(root/name,ids) if j*5 in ANGLES+[160]}
    masks = read('aloi_mask4.tar')
    images = read('aloi_red4_view.tar')
    engine = Engine()

    @lru_cache(None)
    def get(i,angle,palette,gain=1):
        im = paint(images[i,angle],palette.removeprefix('mixed-'),gain)
        if palette.startswith('mixed-'):
            mask = masks[i,angle] > 0
            dist = cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
            indices = np.flatnonzero(mask)
            order = np.argsort(-dist.ravel()[indices],kind='stable')
            core = indices[order[:round(.4*len(indices))]]
            dark = paint(images[i,angle],'dark',gain)
            im.reshape(-1,3)[core] = dark.reshape(-1,3)[core]
        try:
            return extract(engine, im, masks[i,angle])
        except ValueError as e:
            if str(e) != 'No usable foreground.':
                raise
            return None

    rows=[]
    for p in range(0,n,2):
        pair=ids[p:p+2]
        cases = [('real',['rgb','rgb']),('neutral',['white','dark']),('hue',['red','blue'])]
        if second:
            cases.append(('mixed',['mixed-white','mixed-dark']))
        for group,palettes in cases:
            base,other=palettes[::1 if p%4==0 else -1]
            views=[[get(i,a,base) for a in ANGLES] for i in pair]
            for mode in modes:
                records=[pack(engine,v,mode) for v in views if all(x is not None for x in v)]
                for k,i in enumerate(pair):
                    for role,gain in [('repeat',1)]+[(r,g) for r in ('known','unknown') for g in (1,.65,1.15)]:
                        unseen=role=='unknown'
                        qid=ids[(p+2+k)%n] if unseen and group=='real' else i
                        query=get(qid,0 if role=='repeat' else 160,other if unseen else base,gain)
                        expected='Unknown' if unseen else 'AB'[k]
                        pred='invalid'
                        raw=final=''
                        if query is not None and len(records)==2:
                            scores,before=compare(engine,query,records,mode)
                            pred=decide(scores)
                            raw=float(max(before))
                            final=float(max(scores))
                        rows.append(dict(group=group,base=base,A=pair[0],B=pair[1],query=qid,
                            role=role,gain=gain,mode=mode,expected=expected,prediction=pred,
                            raw_max=raw,decision_max=final))
        print('pair',1+p//2,flush=True)
    with (HERE/f'{prefix}-trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    with threadpool_limits(1):
        run(Path(sys.argv[1]), '--second' in sys.argv)
