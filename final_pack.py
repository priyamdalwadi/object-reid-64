"""Independent calibration and packing. No validation decisions here."""
import csv,json
from pathlib import Path
import numpy as np
from final_eligible import CATS
from quarter_final import ROOT,BASE,read,digest,subset,threadpool_limits
from reference import support,affine
from center import center
from turn import pack


def check():
    sample=BASE/'final-eligible.csv'
    assert digest(sample)==digest(Path('abo')/sample.name)
    records=list(csv.DictReader(sample.open()))
    assert len(set(r['spin'] for r in records))==435
    assert len(set(r['sha256'] for r in records))==len(records)==1740
    used=[]
    for cat,n in CATS.items():
        batch=[r for r in records if r['category']==cat]
        assert len(batch)==4*(34+n)
        for i in range(34+n):
            a=batch[4*i:4*i+4]
            assert len(set(r['spin'] for r in a))==1
            assert [int(r['degrees']) for r in a]==[0,90,180,270]
            assert all(r['role']==('known' if i<22 else 'absent' if i<22+n else 'ref') for r in a)
            assert all(int(r['direction'])==[90,270][i%2] for r in a)
            used.extend(a if i<22 or i>=22+n else [a[1+2*(i%2)]])
    return used


def main():
    used=check()
    lock=next(csv.DictReader((BASE/'final-lock.csv').open()))
    assert digest(ROOT/'log-base.npz')==lock['base']
    assert digest(ROOT/'final-fit.npz')==lock['sha']
    from opposite_extract import extract
    extract(used,'final-images')
    data=read('final-images')
    model=read('final-fit')
    pos=0
    hashes={}
    for cat,n in CATS.items():
        known=subset(data,slice(pos,pos+88))
        absent=subset(data,slice(pos+88,pos+88+n))
        refs=subset(data,slice(pos+88+n,pos+136+n))
        pos+=136+n
        u,v=affine(support(refs),model,'mad')
        m=center(subset(refs,slice(0,None,4)),.5)
        blob=pack(m,known,2)
        assert len(blob)==1408
        q={k:np.vstack([known[k][1::2],absent[k]]) for k in known}
        gallery=ROOT/(cat+'.bin')
        shared=ROOT/(cat+'-domain.npz')
        probes=ROOT/(cat+'-probes.npz')
        gallery.write_bytes(blob)
        np.savez(shared,low_mean=m['low_mean'],sig_mean=m['sig_mean'],u=u,v=v)
        np.savez(probes,**q)
        for p in [gallery,shared,probes]:
            hashes[p.name]=digest(p)
    assert pos==len(data['low'])
    (ROOT/'final-hashes.json').write_text(json.dumps(hashes,indent=2,sort_keys=True))


if __name__=='__main__':
    with threadpool_limits(1):
        main()
