"""Factor and quantize auxiliary maps used only in query normalization."""
from bank_shift import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                        audit,threadpool_limits,candidate_scores,measurements,
                        outcomes,perf_counter,MASK,verify,run)
from record64 import normalize


def weights(parts,kind):
    matrices=[]
    storage=0
    for support,hist,mapping in parts:
        m=support[0]
        if m.get('levels') is not None:
            storage+=m['levels'].nbytes
        params={}
        for k,a in mapping.items():
            b,width=m['pyramid'][k]
            assert width==16 and b.shape==(768,64)
            if kind=='dense':
                storage+=a.nbytes+b.nbytes
                params[k]=a,b
            else:
                w=a@b
                assert w.dtype==np.float32
                scale=None
                if kind=='int8':
                    scale=abs(w).max(0)/127
                    scale[scale==0]=1
                    assert scale.dtype==np.float32
                    w=np.rint(w/scale).clip(-127,127).astype('i1')
                    storage+=scale.nbytes
                storage+=w.nbytes
                params[k]=w,scale
        matrices.append(params)
    return matrices,storage


def score_bank(kind,params,parts,side,means,pack,hist,model,scale):
    start=perf_counter()
    scores=[]
    directions=[]
    for matrices,(support,values,_) in zip(params,parts):
        m=support[0]
        q={}
        for k,(w,b) in matrices.items():
            assert np.array_equal(means[k],m[k+'_mean'])
            x=side[k]-means[k]
            if kind=='dense':
                q[k]=x@w+means[k]
                u=normalize(normalize(q[k]-means[k])@b)
            else:
                if kind=='int8':
                    full=np.multiply(w,b,dtype='f')
                    q[k]=x@full
                    del full
                else:
                    q[k]=x@w
                u=normalize(q[k])
            directions.append(u)
        if kind!='dense':
            # Only the decoded pulse directions and widths are needed here.
            compact={k:m[k] for k in ('palette_metric','extra_rows','breadth','levels') if k in m}
            compact.update(bank_projected=True,pyramid={k:(True,16) for k in q})
            support=(compact,*support[1:])
        probe=(None,q,*pack[2:5],None)
        s,ok=candidate_scores(support,values,probe,hist[1::2],model,scale,True)
        assert np.array_equal(ok,s>MASK)
        scores.append(s)
    return np.hstack(scores),np.stack(directions),perf_counter()-start


def corrections(z):
    sorted_z=np.sort(z,axis=1)
    for n in (4,1,2,8,16):
        top=sorted_z[:,-n:]
        yield str(n),np.where(top[:,0]>MASK,top.mean(1),0.)
    peak=z.reshape(len(z),4,32).max(2)
    yield 'blocks',np.where((peak>MASK).all(1),peak.mean(1),0.)


def main():
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'bank-shift.csv').open())
           if float(r['weight'])==1}
    rows=[]
    logs=[]
    def observer(mode,i,model,scale,ca,ev,packs,cohorts,banks,queries,means):
        reference={}
        for kind in ('dense','float','int8'):
            params,storage=weights(banks,kind)
            results={}
            for stage,data,(pack,hist),side in zip(['cal','eval'],[ca,ev],packs,queries):
                off,_=candidate_scores(pack,hist,*cohorts['setup'],model,scale)
                s=adjust(masked(model,data),.25*off['maximum'])
                z,u,elapsed=score_bank(kind,params,banks,side,means,pack,hist,model,scale)
                valid=z>MASK
                use=valid.sum(1)>=4
                assert np.array_equal(use,pack[4])
                top=np.argsort(-z[use],axis=1,kind='stable')[:,:4]
                offsets=dict(corrections(z))
                if kind=='dense':
                    reference[stage]=z,u,top,offsets
                original,unit,old,base=reference[stage]
                assert np.array_equal(valid,original>MASK)
                error=abs(z-original)[valid]
                drift=np.linalg.norm(u[:,use]-unit[:,use],axis=2)
                if kind=='float':
                    assert error.max()<1e-4 and drift.max()<1e-4
                overlap=(top[:,:,None]==old[:,None,:]).any(2).mean()
                logs.append(dict(mode=mode,panel=i,stage=stage,kind=kind,bytes=storage,
                                 max_direction=drift.max(),max_logit=error.max(),mae=error.mean(),
                                 overlap=overlap,seconds=elapsed,
                                 offset_mae=abs(offsets['4']-base['4'])[use].mean()))
                for rule,q in offsets.items():
                    adjusted=np.where(data[1],s-.25*q[:,None],s)
                    verify(s,adjusted)
                    results.setdefault(rule,[]).append(adjusted)
            for rule,(c,e) in results.items():
                cal=[gallery(c,0)[:2]]
                t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
                h=gates(cal,.5)[1]
                block=trials(e,140)
                hit,err,detail=outcomes(block,t,h)
                if kind=='dense':
                    reference[rule]=hit,err,t,h
                    if rule=='4':
                        order=detail[1]
                        ties=detail[2]==detail[3]
                assert np.array_equal(order,detail[1]) and np.array_equal(ties,detail[2]==detail[3])
                ref,absent,rt,rh=reference[rule]
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    if kind=='dense' and rule=='4':
                        assert all(d[k]==int(prior[mode,scope,str(i)][k]) for k in d)
                    rows.append(dict(mode=mode,panel=i,kind=kind,rule=rule,scope=scope,
                                     t=t,h=h,dt=t-rt,dh=h-rh,**d,
                                     changed_hits=(ref!=hit)[:n].sum(),changed_unknown=(absent!=err)[:n].sum()))
            print(mode,i,kind,storage,flush=True)
    run(observer)
    assert len(rows)==216 and len(logs)==36
    save(ROOT/'compact-bank.csv',rows)
    save(ROOT/'compact-bank-cost.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
