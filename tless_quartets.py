"""Metadata eligibility. From CameraLab."""
from tless_inventory import verified,csv,np,Path


def collect(i,j,e,q,h,d,v):
    def group(x):
        return x.reshape(4,18)
    assert np.allclose(group(h)[:2],group(h)[2:])
    flags=np.stack([group(q).max(0),group(h).max(0),group(d).max(0),np.ptp(group(v),axis=0)])>1
    ok=np.flatnonzero(~flags.any(0))
    rows.append(dict(obj=i,block=j,elevation=e,valid=len(ok),
                     starts=' '.join(map(str,ok)),quarter=flags[0].sum(),half=flags[1].sum(),
                     axis=flags[2].sum(),elev_span=flags[3].sum()))


if __name__=='__main__':
    rows=[]
    assert len(verified(collect))==522
    assert len(rows)==270 and {(r['obj'],r['elevation']) for r in rows}=={
        (i,e) for i in range(1,31) for e in range(5,90,10)}
    with Path('quarter_cache/tless-quartets.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    for e in range(5,90,10):
        counts=[r['valid'] for r in rows if r['elevation']==e]
        print(e,sum(counts),min(counts),sum(bool(n) for n in counts))
