"""Run from CameraLab after probe_gallery."""
from probe_interaction import evaluate,regression,enrich,np,ROOT,save,threadpool_limits
from query_margin import project,normalize,combine,FIELDS,softmax
from turn import pack

ARMS=['cyclic','query','enrollment','both']


def weights(logits,ids):
    mask=ids[:,None]==np.arange(logits.shape[1])//4
    assert np.all(mask.sum(1)==4)
    full=softmax(logits,axis=1)
    held=softmax(np.where(mask,-np.inf,logits),axis=1)
    assert not held[mask].any() and np.allclose(held.sum(1),1)
    return full,held,full[mask].reshape(-1,4).sum(1)


class Exclusion:
    def __init__(self):
        self.logs=[]

    def __call__(self,fold,panels,target,model,bank,make,primary,secondary):
        indices={}
        start=0
        for (cat,angle),d in panels.items():
            if angle==0:
                n=len(d['lab'])//4
                indices[cat]=np.arange(start,start+n)
                start+=n
        assert start*4==len(bank['low'])
        for ((cat,angle),d),(block,x,y) in zip(panels.items(),target):
            ids=indices[cat]
            n=len(ids)
            data=dict(d,lab=d['lab'][:,:16].astype('u1'))
            pre=np.frombuffer(pack(model,data,2),'u1').reshape(n,64)
            export=[]
            base=make(d,export)
            original=np.frombuffer(export[0][0],'u1').reshape(n,64)
            updated=original.copy()
            all_features={arm:[a.copy() for a in base] for arm in ARMS}
            for i,(k,col,width) in enumerate(FIELDS):
                ref=bank[k]
                if angle%90==0:
                    expected=ref.reshape(-1,4,width)[ids][:,(np.arange(4)+angle//90)%4]
                    assert np.allclose(normalize(project(model,k,d[k])[:,:width]),
                                       expected.reshape(-1,width),atol=1e-5)
                sl=slice(col,col+width//8)
                mean=model[k+'_mean']
                v=normalize(d[k][::2]-mean).reshape(n,2,len(mean)).mean(1)+mean
                z=normalize(project(model,k,v)[:,:width]).astype(float)
                bits=np.unpackbits(pre[:,sl],axis=1).astype(float)*2-1
                assert np.array_equal(bits>0,z>=0)
                first,held,mass=weights((bits@ref.T)/(np.sqrt(width)*.05),ids)
                old=np.packbits(z-.5*(first@ref)>=0,axis=1)
                assert np.array_equal(old,original[:,sl])
                updated[:,sl]=np.packbits(z-.5*(held@ref)>=0,axis=1)
                q=normalize(normalize(d[k][1::2]-mean)@model[k+'_proj'][:,:width]).astype(float)
                full,removed,qmass=weights((q@ref.T)/.05,np.repeat(ids,2))
                for role,value in [('query',qmass),('enrollment',mass)]:
                    self.logs.append(dict(fold=fold,category=cat,start=angle,key=k,role=role,
                        n=len(value),total=value.sum(),median=np.median(value),
                        p95=np.quantile(value,.95),maximum=value.max()))
                for arm,(a,b) in all_features.items():
                    record=updated if arm in ['enrollment','both'] else original
                    code=np.unpackbits(record[:,sl],axis=1).astype(float)*2-1
                    w=removed if arm in ['query','both'] else full
                    score=normalize(q-.5*(w@ref))@code.T/np.sqrt(width)
                    a[:,:,i]=b[:,:,i]=score
            assert len(updated.tobytes())==n*64
            for arm,(a,b) in all_features.items():
                z,u=primary(a),secondary(b)
                result=combine(z,u)[0]['scaled_score']
                label=enrich((result,x,{}),z,u)[2]['cyclic']
                if arm=='cyclic':
                    assert np.array_equal(a,base[0]) and np.array_equal(b,base[1])
                    assert np.array_equal(label,y['cyclic'])
                else:
                    y[arm]=label


def fit(source,target):
    def solve(arm):
        a=[(b,x,y['cyclic']) for b,x,y in source]
        b=[(b,x,y[arm]) for b,x,y in target]
        maps,m,_=regression(a,b,.1,True)
        return lambda x:(x-m)@maps['both']
    return {arm:solve(arm) for arm in ARMS}


if __name__=='__main__':
    with threadpool_limits(1):
        hook=Exclusion()
        evaluate(fit,'bank-self',target_hook=hook)
        save(ROOT/'bank-self-mass.csv',hook.logs)
