"""Ablate projection and signs while keeping auxiliary channels identical."""
from studio_geometry import record,features
from nuisance import (np,BASE,ROOT,save,csv,threadpool_limits,datasets,profiles,
                      transform,enroll,compare,subset,verify,fit_scores,simulate,report)
from record64 import normalize
from ceilings import table,maximum


def inputs():
    geom=np.load(ROOT/'studio.npz')
    colors=np.load(ROOT/'signed.npz')
    for i,c,ref,d,z in datasets():
        v=geom['arr_'+str(i)]
        p=profiles(z,colors['arr_'+str(i)])
        a,_=transform(ref,d,4,.5)
        m,blob,pad=enroll(ref,subset(a,slice(0,None,2)),p[::2])
        raw=compare(m,pad,subset(a,slice(1,None,2)),p[1::2],'control')
        rec=record(blob,v[::2,:6],'shape')
        x,_=features(raw,rec,v[1::2,:6],'shape',1,0)
        r=np.frombuffer(rec,'u1').reshape(-1,64)
        fields=[]
        for key,width,offset in [('low',160,0),('sig',96,20)]:
            mu=ref[key][::2].mean(0)
            e=normalize(a[key][::2]-mu).reshape(len(r),2,-1).mean(1)
            e=normalize((e+mu)-mu)
            q=normalize(a[key][1::2]-m[key+'_mean'])
            proj=m[key+'_proj'][:,:width]
            ep=normalize(e@proj)
            qp=normalize(q@proj)
            bits=r[:,offset:offset+width//8]
            assert np.array_equal(bits,np.packbits(ep>=0,axis=1))
            fields.append(dict(S=(bits,qp),P=(ep.astype('<f4'),qp),F=(e.astype('<f4'),q)))
        yield i,c,r[:,32:],fields,x


def score_fields(aux,fields,x,mode):
    parts=[f[k][0].view('u1').reshape(len(aux),-1) for f,k in zip(fields,mode)]
    blob=np.hstack(parts+[aux]).tobytes()
    r=np.frombuffer(blob,'u1').reshape(len(aux),-1)
    assert np.array_equal(r[:,-32:],aux)
    pos=0
    y=x.copy()
    for j,(f,k,part) in enumerate(zip(fields,mode,parts)):
        b=r[:,pos:pos+part.shape[1]].copy()
        pos+=b.shape[1]
        query=f[k][1].astype(float)
        if k=='S':
            signs=np.unpackbits(b,axis=1).astype(float)*2-1
            s=query@signs.T/np.sqrt(signs.shape[1])
        else:
            s=query@b.view('<f4').astype(float).T
        cos=(r[:,-8+j].astype(float)-128)/127
        y[:,:,j]=(s/np.sqrt((1+cos)/2).clip(.5)).clip(-1,1)
    if mode=='SS':
        assert np.array_equal(x,y)
    return y,r.shape[1]


def diagnostic(parts,first):
    cols=list(zip(*(table(part,first) for part in parts)))
    k,u,p=map(np.hstack,cols[:3])
    known,absent=map(sum,cols[3:])
    hits,bad,pair,t,h=maximum(k[[0,2]],u[[0,2]],p[0],(absent-1)//100,(p.shape[1]-1)//100,False)
    return dict(known=known,correct=hits,unknown=bad,absent=absent,
                false_pairs=pair,pairs=p.shape[1],t=t,h=h)


def run():
    bank=list(inputs())
    results=[]
    audit=[]
    limits=[]
    for mode in ['SS','PS','SP','PP','FS','SF','FF']:
        panels=[]
        for i,c,aux,fields,x in bank:
            y,size=score_fields(aux,fields,x,mode)
            panels.append((i,c,y))
            truth=np.eye(len(aux),dtype=bool).repeat(2,0)
            for j in range(2):
                a=y[:,:,j]
                audit.append(dict(mode=mode,panel=i,category=c,branch=j,record_bytes=size,
                                  positive=a[truth].mean(),negative=a[~truth].mean(),
                                  positive_sd=a[truth].std(),negative_sd=a[~truth].std(),
                                  clipped=(abs(a)>=1).mean()))
        parts=list(fit_scores(panels))
        rows=[]
        for i,c,s,t,h in parts:
            rr,_,_=simulate(s,i,c,t,h)
            rows.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
        out=report(rows)
        if mode=='SS':
            verify(out,'shape_clean','studio-summary.csv')
        results.extend(out)
        for first in [True,False]:
            d=diagnostic(parts,first)
            limits.append(dict(mode=mode,record_bytes=size,scope='first' if first else 'all',**d))
            print('hindsight',mode,size,d['correct'],flush=True)
    for tag,data in [('summary',results),('audit',audit),('hindsight',limits)]:
        save(ROOT/('bitloss-'+tag+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
