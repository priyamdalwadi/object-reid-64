"""Counterfactual audit only. From CameraLab after neighbor_cache."""
from neighbor_profile import np,CATS,ROOT,read,inputs,path,sha256,table,save,threadpool_limits
from excluded_cache import ANGLES
from record64 import normalize


def cues(g,q):
    def sim(a,b,x):
        bits=np.unpackbits(g[:,a:b],axis=1)*2.-1
        return normalize(x)@bits.T/np.sqrt(bits.shape[1])
    x=q[:,None,320:336].reshape(len(q),1,4,4)
    y=g[None,:,48:].reshape(1,len(g),4,4)
    mask=(x[...,0]>0)&(y[...,0]>0)
    count=mask.sum(2)
    diff=(x-y)*mask[...,None]
    denom=np.where(count>0,count,np.nan)
    color=np.linalg.norm(diff[:,:,:,:3].sum(2),axis=2)/denom
    edge=abs(diff[...,3]).sum(2)/denom
    aspect=g[:,23]/42.5-3
    scores=dict(dino=sim(0,23,q[:,:184]),sig=sim(32,48,q[:,192:320]),
                lab=-color,edge=-edge,aspect=-abs(q[:,-1,None]-aspect))
    valid=x[:,0,:,0]>0
    mean=(x[:,0,:,3]*valid).sum(1)/np.maximum(1,valid.sum(1))
    return scores,count,aspect,np.where(valid.any(1),mean,np.nan)


def analyze(fold,cat,start,v,g,q,t,h):
    s,m,c,right,probe=v
    n=len(g)
    idx=2*probe+np.arange(2*n)%2
    known=np.broadcast_to(np.arange(2*n)<44,idx.shape)
    ids=(np.arange(n)[:,None]+np.arange(22))%n
    winner=(np.arange(n)[:,None]+s.argmax(2))%n
    ok=(s.max(2)>=t)&(c>=h)
    lead=known&(winner==probe)
    eligible=lead&(s.max(2)>=t)
    assert np.array_equal(lead[:,:44],right)
    for scope,stop in [('all',n),('first',1)]:
        ref,=[r for r in archive if r['arm']=='excluded' and r['scope']==scope
              and int(r['fold'])==fold and r['category']==cat and int(r['start'])==start]
        for key,mask in dict(correct=ok&lead,rank=lead,eligible=eligible,known=known,
                unknown=ok&~known,absent=~known,wrong=known&ok&~lead,
                false_pairs=(s>=t)&m,pairs=m).items():
            assert int(ref[key])==mask[:stop].sum()
    signals,bands,aspect,edge=cues(g,q)
    colors=-signals['lab'][idx[:,:,None],ids[:,None,:]]
    near=np.where(m&np.isfinite(colors),colors,np.inf).min(2)
    strata={'all':np.ones_like(ok)}
    for a in [0,1]:
        for b in [0,1]:
            strata[f'thin_q{a}_g{b}']=((q[idx,-1]<-1)==a)&((aspect[probe]<-1)==b)
    for label,val,low in [('edge',edge[idx],edge[idx]<16),('color',near,near<=5)]:
        strata[label+'_low']=np.isfinite(val)&low
        strata[label+'_high']=np.isfinite(val)&~low
        strata[label+'_missing']=~np.isfinite(val)
    for label,mask in strata.items():
        k,u=mask&known,mask&~known
        key=dict(category=cat,fold=fold,start=start,stratum=label)
        def unique(x):
            return len(np.unique(idx[x]))
        row=dict(key,known=k.sum(),rank_loss=(k&~lead).sum(),raw_loss=(k&lead&~eligible).sum(),
             confidence_loss=(k&eligible&~ok).sum(),correct=(k&lead&ok).sum(),wrong=(k&~lead&ok).sum(),
             absent=u.sum(),unknown=(u&ok).sum(),known_slots=unique(k),hit_slots=unique(k&lead&ok),
             absent_slots=unique(u),error_slots=unique(u&ok))
        assert sum(row[f] for f in ['rank_loss','raw_loss','confidence_loss','correct'])==k.sum()
        results.append(row)
        for kind,subset in [('absent',u),('accepted',u&ok)]:
            i,j,z=idx[subset],probe[subset],winner[subset]
            assert (j!=z).all() and (i//2==j).all()
            r=dict(key,kind=kind,n=len(i),slots=unique(subset),
                   mate_bands=bands[i,j].sum(),rival_bands=bands[i,z].sum())
            for name,score in signals.items():
                d=score[i,j]-score[i,z]
                valid=np.isfinite(d)
                win=d>1e-10
                tie=abs(d)<=1e-10
                r[name+'_wins']=win.sum()
                r[name+'_ties']=tie.sum()
                r[name+'_missing']=(~valid).sum()
                count=np.bincount(i[valid])
                total=np.bincount(i[valid],weights=(win+.5*tie)[valid])
                r[name+'_slot_sum']=(total[count>0]/count[count>0]).sum()
                r[name+'_slots']=(count>0).sum()
            comparisons.append(r)


if __name__=='__main__':
    results,comparisons=[],[]
    archive=table('category-drop')
    with threadpool_limits(1):
        for cat in CATS:
            for fold in range(2):
                gate,=[r for r in table('category-drop-audit') if r['omit']==cat and int(r['fold'])==fold]
                _,tests=read(cat,fold)
                with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
                    for j,(a,v) in enumerate(zip(ANGLES,tests),24):
                        buf=z[f'buf{j}']
                        assert sha256(buf.tobytes()).hexdigest()==base[f'order{j}']
                        analyze(fold,cat,a,v,buf,z[f'q{j}'],float(gate['t']),float(gate['h']))
    save(ROOT/'view-cues.csv',results)
    save(ROOT/'view-cues-comparison.csv',comparisons)
    print(len(results),len(comparisons))
