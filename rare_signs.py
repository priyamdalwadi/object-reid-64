"""Run from CameraLab after neighbor_cache."""
from neighbor_profile import (defaultdict,CATS,read,np,ROOT,threadpool_limits,path,inputs,
                              sha256,table,audit,save,fusion)
from excluded_cache import ANGLES


class Model:
    arms=(8,12,16)
    train=staticmethod(fusion.training)


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.isfinite(norm).all() and norm.min()>0
    return x/norm


def extract(v,g,q):
    s,_,_,_,probe=v
    n=len(g)
    assert g.shape==(n,64) and q.shape==(2*n,337)
    ids=(np.arange(n)[:,None]+np.arange(22))%n
    idx=2*probe+np.arange(2*n)%2
    win=s.argmax(2)
    mask=np.arange(22)==win[...,None]
    ordinary,rare,parts=[],[],[]
    for start,end,offset in [(0,23,0),(32,48,192)]:
        bits=np.unpackbits(g[:,start:end],axis=1)*2.-1
        a=bits[ids]
        parts.append(a)
        count=(22+a*a.sum(1,keepdims=True))/2
        assert count.min()>=1 and count.max()<=22
        assert np.array_equal(count[:,0],1+(a[:,:1]==a[:,1:]).sum(1))
        query=unit(q[:,offset:offset+bits.shape[1]])[idx]
        def pair(rec):
            score=query@unit(rec).transpose(0,2,1)
            lead=score[mask].reshape(win.shape)
            rival=np.where(mask,-np.inf,score).max(2)
            return lead,lead-rival
        plain=pair(a)
        assert np.allclose(plain,pair(.75*a))
        ordinary.extend(plain)
        rare.extend(pair(-np.log(count/23)*a))
    allbits=np.concatenate(parts,axis=2)
    sim=allbits@allbits.transpose(0,2,1)/312
    density=np.median(np.where(np.eye(22,dtype=bool),-np.inf,sim).max(2),axis=1)
    return np.stack(ordinary+rare,axis=2),density


def report(cat,fold,dens):
    cutoff=np.median(np.concatenate(dens[:24]))
    prev={}
    for width in Model.arms:
        r,=[r for r in fusion.audit if r['category']==cat and r['fold']==fold and
            r['width']==width and r['role']=='cross']
        for start,d,v in zip(ANGLES,dens[24:],out[cat,fold,width]):
            s,m,c,right,_=v
            raw=s>=r['t']
            ok=raw.any(2)&(c>r['h'])
            hit=right&ok[:,:44]
            err=ok[:,44:]
            if width==8:
                prev[start]=raw
            assert np.array_equal(prev[start],raw)
            if width==12:
                prev[start,'ref']=hit,err
            if width==16:
                a,b=prev[start,'ref']
                for high in [False,True]:
                    take=(d>=cutoff)==high
                    detail.append(dict(category=cat,fold=fold,start=start,high=int(high),cutoff=cutoff,
                        galleries=take.sum(),known=hit[take].size,absent=err[take].size,
                        correct=hit[take].sum(),unknown=err[take].sum(),gained=(hit&~a)[take].sum(),
                        lost=(~hit&a)[take].sum(),added=(err&~b)[take].sum(),prevented=(~err&b)[take].sum()))


if __name__=='__main__':
    out,detail=defaultdict(list),[]
    fusion.rows,fusion.audit=[],[]
    prior=table('excluded-fusion')
    with threadpool_limits(1):
        for cat in CATS:
            for fold in range(2):
                cb,tests=read(cat,fold)
                extra,dens=[],[]
                with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
                    for i,v in enumerate(cb+tests):
                        buf=z[f'buf{i}']
                        assert sha256(buf.tobytes()).hexdigest()==base[f'order{i}']
                        x,d=extract(v,buf,z[f'q{i}'])
                        extra.append(x)
                        dens.append(d)
                fusion.study(cat,fold,extra,out,Model)
                for row in fusion.rows[-24:-16]:
                    assert row['width']==8
                    ref,=[r for r in prior if all(r[k]==str(row[k]) for k in
                          ['category','fold','start','scope','width'])]
                    assert all(str(val)==ref[k] for k,val in row.items() if k not in
                               ('added','prevented','lost','gained'))
                report(cat,fold,dens)
                print(cat,fold,flush=True)
        assert len(fusion.rows)==192 and len(detail)==64
        save(ROOT/'rare-signs.csv',fusion.rows)
        save(ROOT/'rare-signs-audit.csv',fusion.audit)
        save(ROOT/'rare-signs-density.csv',detail)
        audit(out,'rare-signs',Model.arms)
