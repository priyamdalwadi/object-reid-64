"""Role-paired reference similarities in a 64-byte appearance record."""
from bitloss import (np,BASE,ROOT,csv,save,threadpool_limits,datasets,transform,
                     normalize,inputs)
from nuisance import evaluate,verify
from uncertainty import center,subset
from opposite_pool import groups
from final_eligible import CATS


def ids():
    pools=list(groups())
    rows=list(csv.DictReader((BASE/'final-eligible.csv').open()))
    for c in CATS:
        part=[r for r in rows if r['category']==c]
        assert all(int(r['degrees'])==90*(i%4) for i,r in enumerate(part))
        assert all(len(set(r['spin'] for r in part[i:i+4]))==1 for i in range(0,len(part),4))
        pools.append([r['spin'] for r in part[::4]])
        assert [r['role']=='ref' for r in part[::4]]==[False]*(len(pools[-1])-12)+[True]*12
    flat=sum(pools,[])
    assert len(set(flat))==len(flat)==1167
    return pools


def unit(x):
    assert (np.linalg.norm(x,axis=1)>1e-12).all()
    return normalize(x)


def references(ref):
    a,_=transform(ref,ref,4,.5)
    m=center(subset(ref,slice(0,None,4)),.5)
    result=[]
    for key in ['low','sig']:
        role=[]
        for j in [0,1]:
            u=unit(a[key][j::2]-ref[key][j::2].mean(0))
            role.append(unit(u.reshape(12,2,-1).mean(1)))
        result.append((*role,m[key+'_proj']))
    return result


def code(y):
    y=y.clip(-1,1)
    return (8+np.rint(7*np.sign(y)*np.sqrt(abs(y)))).astype('u1')


def decode(q):
    assert (q>0).all()
    u=(q.astype(float)-8)/7
    return u*abs(u)


def relative(x):
    x=x-x.mean(1,keepdims=True)
    return np.where(np.linalg.norm(x,axis=1,keepdims=True)<1e-12,0,normalize(x))


def make(aux,fields,x,refs,mode):
    widths=[160,96] if mode.startswith('full') else [96,64]
    signs=[a['S'][0][:,:w//8] for a,w in zip(fields,widths)]
    extra=np.zeros((len(x[0]),32-sum(widths)//8),'u1')
    if mode=='explicit':
        codes=[code(a['F'][0]@r[0].T) for a,r in zip(fields,refs)]
        extra=(codes[0]<<4)|codes[1]
    packed=np.hstack([*signs,extra,aux])
    blob=packed.tobytes()
    assert len(blob)==64*len(aux)
    rec=np.frombuffer(blob,'u1').reshape(-1,64)
    assert np.array_equal(rec,packed)
    main=x.copy()
    terms=[main]
    storage=cost=extremes=offset=0
    for j,(width,a,(front,side,proj)) in enumerate(zip(widths,fields,refs)):
        b=rec[:,offset:offset+width//8]
        offset+=width//8
        bits=np.unpackbits(b,axis=1).astype(float)*2-1
        q=a['F'][1]
        qp=unit(q@proj[:,:width])
        cosine=qp.astype(float)@bits.T/np.sqrt(width)
        r=(rec[:,56+j].astype(float)-128)/127
        main[:,:,j]=(cosine/np.sqrt((1+r)/2).clip(.5)).clip(-1,1)
        if mode=='explicit':
            nib=rec[:,20:32]>>4 if j==0 else rec[:,20:32]&15
            assert np.array_equal(nib,codes[j])
            extremes+=int(((nib==1)|(nib==15)).sum())
            gallery=decode(nib)
            probe=q@side.T
            storage+=front.nbytes+side.nbytes
            cost+=side.size
        elif mode.endswith('derived'):
            f=np.packbits(front@proj[:,:width]>=0,axis=1)
            s=unit(side@proj[:,:width])
            gallery=bits@(np.unpackbits(f,axis=1).astype(float)*2-1).T/width
            probe=qp@s.T
            storage+=f.nbytes+s.nbytes
            cost+=s.size
        else:
            continue
        terms.append(relative(probe)@relative(gallery).T)
    assert np.array_equal(main[:,:,2:],x[:,:,2:])
    if widths[0]==160:
        assert np.allclose(main,x,rtol=0,atol=1e-6)
    return np.dstack(terms),dict(shared_bytes=storage,query_products=cost,extremes=extremes)


def run():
    pools=ids()
    banks=list(inputs())
    refs=[references(ref) for i,c,ref,d,z in datasets()]
    out=[]
    audit=[]
    shifts=[]
    for mode in ['full','short','full-derived','short-derived','explicit']:
        panels=[]
        for i,c,aux,f,x in banks:
            assert len(aux)==len(pools[i])-12
            y,cost=make(aux,f,x,refs[i],mode)
            panels.append((i,c,y))
            audit.append(dict(mode=mode,panel=i,category=c,objects=len(aux),**cost))
        rr,counts=evaluate(mode,panels)
        if mode=='full':
            verify(counts,'shape_clean','studio-summary.csv')
        out.extend(counts)
        shifts.extend(rr)
    for name,rows in [('audit',audit),('summary',out),('shifts',shifts)]:
        save(ROOT/('landmark-'+name+'.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
