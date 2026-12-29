"""Matched feature ablations and baseline-defined pillow diagnostic."""
from pose_fold import (split,coverage,table,read,subset,datasets,np,save,ROOT,
                       StandardScaler,scores,evaluate,threadpool_limits,encoder,rotate,ANGLES)
from lookalikes import fit

GROUPS=dict(dino=[0],sig=[1],light=[2,6,10],chroma=[3,4,7,8,11,12],edge=[5,9,13],coverage=[14])


def run():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    base=encoder(train)
    cal=[fetch(ix[40:80]) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    assert sorted(sum(GROUPS.values(),[]))==list(range(15))
    ids=[r['spin'] for r in manifest if r['category']=='PILLOW' and r['degrees']=='45']
    published={(r['spin'],int(r['start'])):r for r in table('azimuth-ids') if r['category']=='PILLOW'}
    never=np.array([sum(int(published[k,s][key]) for s in ANGLES for key in ['plus','minus'])==0 for k in ids])
    assert len(ids)==121 and never.sum()==67
    x=base(train)
    calibration=list(map(base,cal))
    panels={k:base(d) for k,d in test.items()}
    rows,terms,paired,changes=[],[],[],[]
    control={}
    for arm in ['base','dino','sig','light','chroma','edge','tail','neural']:
        drop=GROUPS.get(arm,dict(base=[],tail=list(range(2,15)),neural=[0,1]).get(arm))
        keep=np.setdiff1d(np.arange(15),drop)
        cols=slice(None) if arm=='base' else keep
        scale=StandardScaler().fit(x[:,:,cols].reshape(-1,len(keep)))
        def design(v):
            return np.dstack([(v[:,:,cols]-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        blocks=[scores(design(v)@w,0) for v in calibration]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        known=[]
        for (group,cat,angle),v in panels.items():
            mat=design(v)
            z=mat@w
            for row in evaluate(z,t,h):
                if arm=='base':
                    prior,=[r for r in table('pose-fold') if r['fit']==r['cal']=='1' and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==.08585870779414241 and h==6.663939191081735
                rows.append(dict(drop=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
            if cat!='PILLOW':
                continue
            s,mask,c,right,probe=scores(z,0)
            accept=(s.max(2)>=t)&(c>=h)
            hit=accept[:,:44]&right
            err=accept[:,44:]
            def count(a):
                return np.bincount((probe[:,:44] if a.shape[1]==44 else probe[:,44:])[a],minlength=len(ids))
            hits=count(hit)
            known.append(hits)
            if arm=='base':
                control[angle]=hit,err
                for i,k in enumerate(ids):
                    r=published[k,angle]
                    assert hits[i]==int(r['plus'])+int(r['minus']) and count(err)[i]==int(r['unknown'])
                q=probe[:,:44]*2+np.arange(44)%2
                competitor=np.where(mask[:,:44],s[:,:44],-np.inf).argmax(2)
                rival=(np.arange(len(ids))[:,None]+competitor)%len(ids)
                true=mat[q,q//2]*w
                alternative=mat[q,rival]*w
                assert np.all(rival!=q//2)
                assert np.allclose(true.sum(2),z[q,q//2])
                assert np.allclose(alternative.sum(2),np.where(mask[:,:44],s[:,:44],-np.inf).max(2))
                raw=z[q,q//2]>=t
                for label,include in [('never',never),('other',~never)]:
                    m=include[q//2]
                    fields=dict(cohort=label,start=angle,n=m.sum(),rank_miss=(m&~right).sum(),
                           raw_miss=(m&right&~raw).sum(),confidence_miss=(m&right&raw&~hit).sum(),
                           correct=(m&hit).sum())
                    for name,idx in dict(GROUPS,intercept=[15]).items():
                        fields[name]=true[m][:,idx].sum(1).mean()
                        fields[name+'_margin']=(true-alternative)[m][:,idx].sum(1).mean()
                    terms.append(fields)
            prev,bad=control[angle]
            delta=[count(x) for x in [hit&~prev,prev&~hit,err&~bad,bad&~err]]
            for i,k in enumerate(ids):
                paired.append(dict(drop=arm,start=angle,spin=k,never=int(never[i]),hits=hits[i],
                    gained=delta[0][i],lost=delta[1][i],added=delta[2][i],removed=delta[3][i]))
        a=np.stack(known)>0
        changes.append(dict(drop=arm,rescue=(never&a.any(0)).sum(),every=(never&a.all(0)).sum(),
                            lost=(~never&~a.any(0)).sum()))
    assert len(rows)==352 and len(terms)==8 and len(paired)==3872
    for name,data in [('cue-ablation',rows),('cue-terms',terms),('cue-paired',paired),('cue-changes',changes)]:
        save(ROOT/(name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
