"""Compare compact neural prefixes and added foreground descriptors."""
from functools import lru_cache
from record64 import normalize
from brand import thresholds
from rotation import (np,BASE,ROOT,csv,save,threadpool_limits,transformed,
                      subset,datasets,logistic,score,simulate)


def average(v):
    pair=v[::2].reshape(-1,2,16)
    count=(pair[:,:,0]>0).sum(1)
    return np.rint(pair.sum(1)/np.maximum(1,count[:,None])).astype('u1')


def distance(records,probes):
    delta=abs(probes[:,None].astype(float)-records[None])
    valid=probes.any(1)[:,None]&records.any(1)[None,:]
    if np.array_equal(records.any(1),records[:,0]>0):
        assert np.array_equal(valid,(probes[:,None,0]>0)&(records[None,:,0]>0))
    return np.log1p(delta.reshape(len(probes),len(records),4,4).mean(2))*valid[:,:,None]


def channels(refs,d,z,v,mode):
    a={k:np.repeat(t[::2],2,axis=0) for k,t in d.items()}
    m,base,q,_=transformed(refs,a,subset(d,slice(1,None,2)),'role')
    signs=np.frombuffer(base,'u1').reshape(-1,64)
    full=mode=='full'
    mid=mode in ('mid','midcolor')
    dims=(32,16) if full else (26,14) if mid else (20,12)
    fields=[signs[:,:dims[0]],signs[:,32:32+dims[1]],average(z)]
    active={'mid':[],'midcolor':[0,1],'full':[],'short':[],'color':[0,1],'contrast':[2,3],'both':[0,1,2,3]}[mode]
    if not full:
        extra=average(v).reshape(-1,4,4)
        extra[:,:,list(set(range(4))-set(active))]=0
        fields.append(extra[:,:,:2].reshape(-1,8) if mid else extra.reshape(-1,16))
    blob=np.hstack(fields).tobytes()
    assert len(blob)==64*len(signs)
    r=np.frombuffer(blob,'u1').reshape(-1,64)
    assert np.array_equal(r,np.hstack(fields))
    p=0
    terms=[]
    for key,width in zip(['low','sig'],dims):
        bits=np.unpackbits(r[:,p:p+width],axis=1).astype(float)*2-1
        h=normalize(normalize(q[key]-m[key+'_mean'])@m[key+'_proj'][:,:8*width])
        terms.append(h.astype(float)@bits.T/np.sqrt(8*width))
        p+=width
    terms.append(distance(r[:,p:p+16],z[1::2]))
    if active:
        if mid:
            packed=np.zeros((len(r),4,4),'u1')
            packed[:,:,:2]=r[:,56:].reshape(-1,4,2)
        else:
            packed=r[:,48:].reshape(-1,4,4)
        values=packed.reshape(-1,16)
        used=packed[:,:,active]
        assert np.all((used>0).all((1,2))|(used==0).all((1,2)))
        assert not packed[:,:,list(set(range(4))-set(active))].any()
        assert np.array_equal(values.any(1),average(v).any(1))
        terms.append(distance(values,v[1::2])[:,:,active])
    return np.dstack(terms)


def evaluate(mode,panels):
    cats=sorted({c for i,c,x in panels})
    mass={c:1/sum(k==c for i,k,x in panels) for c in cats}
    samples=[]
    for i,c,x in panels:
        n=x.shape[1]
        y=np.eye(n,dtype=bool).repeat(2,0)
        w=np.where(y,1.,1/(n-1))*mass[c]/(4*n)
        samples.append((c,x.reshape(-1,x.shape[2]),y.ravel(),w.ravel()))

    @lru_cache(None)
    def fit(omit):
        train=[a for c,*a in samples if c not in omit]
        data=tuple(map(np.concatenate,zip(*train)))
        assert (np.ptp(data[0],axis=0)>0).all()
        return logistic(data,True)

    rows=[]
    for outer in cats:
        t,h=thresholds([(score(x,fit(tuple(sorted([outer,c])))),mass[c])
                        for i,c,x in panels if c!=outer])
        for i,c,x in panels:
            if c==outer:
                s=score(x,fit((c,)))
                rr,_,_=simulate(s,i,c,t,h)
                rows.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
    return rows


def report(rows):
    out=[]
    for scope in ['first','all']:
        for i in list(range(10))+['pooled']:
            block=[r for r in rows if (scope=='all' or r['shift']==0)
                   and (i=='pooled' or r['panel']==i)]
            row=dict(mode=block[0]['mode'],scope=scope,panel=i,
                     category=block[0]['category'] if i!='pooled' else 'pooled',
                     shifts=len(block),passes=sum(r['correct']>=.85*r['known'] and
                     r['unknown']<.01*r['absent'] and r['false_pairs']<.01*r['pairs'] for r in block))
            for k in list(block[0])[6:]:
                row[k]=sum(r[k] for r in block)
            out.append(row)
            if i=='pooled':
                print(row['mode'],scope,row['correct'],row['unknown'],row['false_pairs'],row['rank'],row['passes'],flush=True)
    return out


def check(rows):
    old={(int(r['panel']),int(r['shift'])):r for r in csv.DictReader((BASE/'brand-shifts.csv').open())
         if r['mode']=='uniform'}
    assert len(rows)==len(old)==1047
    for r in rows:
        prev=old[r['panel'],r['shift']]
        for k in list(r)[6:]:
            assert r[k]==int(prev[k]),(r,k,prev[k])


if __name__=='__main__':
    with threadpool_limits(1):
        bank=list(datasets())
        data=np.load(ROOT/'signed.npz')
        rows=[]
        summary=[]
        for mode in ['full','short','color','contrast','both']:
            panels=[(i,c,channels(refs,d,z,data['arr_'+str(i)],mode)) for i,c,refs,d,z in bank]
            result=evaluate(mode,panels)
            if mode=='full':
                check(result)
            rows.extend(result)
            counts=report(result)
            prior={'full':[(306,4,25,440,3),(29864,531,3469,45682,92)],
                   'short':[(304,4,24,440,3),(29636,518,3465,45605,90)],
                   'color':[(313,5,25,440,3),(30665,468,3495,45648,177)]}
            if mode in prior:
                assert [tuple(r[k] for k in ['correct','unknown','false_pairs','rank','passes'])
                        for r in counts if r['panel']=='pooled']==prior[mode]
            summary.extend(counts)
        save(ROOT/'signed-shifts.csv',rows)
        save(ROOT/'signed-summary.csv',summary)
