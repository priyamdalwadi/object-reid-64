"""From CameraLab after rug_planar. Frozen model checks precede extraction."""
from blend_domains import source_bytes,hashlib
from rug_features import encode,views,crops,cv2,np
from rug_blind import verify,threadpool_limits
from category_drop import CATS,SIZES,table

DOMAINS=['chair','sneaker','vehicle']+CATS


def panel(cat):
    entries=[r for r in table('azimuth-images') if r['category']==cat]
    ids=[r['spin'] for r in entries if r['degrees']=='0']
    bykey={(r['spin'],int(r['degrees'])):r for r in entries}
    order=sorted(ids,key=lambda k:hashlib.sha256(('domain-v1/'+k).encode()).digest())
    assert len(set(order))==len(ids)==sum(s[cat] for s in SIZES)
    assert len(bykey)==len(order)*8
    return [dict(bykey[k,j],file=f'reserve/{k}_{j//5:02d}.jpg') for k in order for j in range(0,360,45)]


def sources():
    raw=source_bytes()
    data={k:[dict(raw=b,sha256=hashlib.sha256(b).hexdigest()) for b in raw[i:j]]
          for k,i,j in [('chair',0,88),('sneaker',88,388),('vehicle',388,1288)]}
    data.update({k:panel(k) for k in CATS})
    assert sum(map(len,data.values()))==4384
    return data


def prepare(r):
    if 'raw' in r:
        return crops(cv2.imdecode(np.frombuffer(r['raw'],np.uint8),1))
    return views(r)


if __name__=='__main__':
    with threadpool_limits(1):
        verify()
        data=sources()
        encode(DOMAINS,data.__getitem__,prepare)
