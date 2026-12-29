"""Run from CameraLab after azimuth and row_warp."""
from cue_ablation import (read,table,subset,datasets,np,ROOT,StandardScaler,rotate,ANGLES,
                          GROUPS,scores,evaluate,save,threadpool_limits)
from look_data import features
from opposite_extract import Path,digest,cv2


def main():
    train,_,_,_,enc=features(True)
    scale=StandardScaler().fit(train.reshape(-1,15))
    model,=[r for r in table('lookalikes-fit') if r['arm']=='smooth']
    w=np.array([float(model['w'+str(i)]) for i in range(16)])
    t,h=.08585870779414241,6.663939191081735
    manifest=table('azimuth-images')
    assert len(set(r['sha256'] for r in manifest))==len(manifest)==3096
    sha={(r['spin'],int(r['degrees'])):r['sha256'] for r in manifest}
    for (spin,a),v in sha.items():
        assert digest(Path('abo/reserve')/f'{spin}_{a//5:02d}.jpg')==v
    ob=read('azimuth')
    thin=read('row-warp')['info'][2928:,0].astype(bool)
    assert len(thin)==len(manifest)
    prior=table('azimuth')
    strata=[r for r in table('row-strata') if r['scope']=='all' and r['arm']=='base' and r['group']=='extra']
    pairs,events,summary=[],[],[]
    for i,cat,_,d,_ in datasets():
        if i<6:
            continue
        ix=np.array([j for j,r in enumerate(manifest[:1548]) if r['category']==cat])
        names=[manifest[j]['spin'] for j in ix[::4]]
        n=len(names)
        assert names==[manifest[1548+j]['spin'] for j in ix[::4]]
        ids=(np.arange(n)[:,None]+np.arange(22))%n
        present=np.zeros((n,n),bool)
        present[np.arange(n)[:,None],ids]=True
        opportunities=(~present).astype(int).T@present
        assert opportunities.sum()==22*n*(n-22)
        counts=np.zeros((n,n,4,2),int)
        for k,a in enumerate(ANGLES):
            x=enc(rotate(subset(ob,ix) if a%90 else d,a))
            terms=(x-scale.mean_)/scale.scale_
            z=np.dstack([terms,np.ones(x.shape[:2])])@w
            for row in evaluate(z,t,h):
                r,=[r for r in prior if r['category']==cat and int(r['start'])==a and r['scope']==row['scope']]
                assert all(str(v)==r[key] for key,v in row.items())
            s,m,c,right,probe=scores(z,0)
            absent=probe[:,44:]
            err=(s[:,44:].max(2)>=t)&(c[:,44:]>=h)
            flags=thin[ix+1548*int(a%90==45)].reshape(n,4)
            narrow=flags[absent,(a//90+1+2*(np.arange(absent.shape[1])%2))%4]
            r,=[r for r in strata if r['category']==cat and int(r['start'])==a and r['thin']=='1']
            assert narrow.sum()==int(r['absent']) and (narrow&err).sum()==int(r['unknown'])
            shifts,col=np.where(err)
            src=absent[shifts,col]
            vals=s[shifts,col+44]
            dst=ids[shifts,vals.argmax(1)]
            assert np.all(~present[shifts,src]&present[shifts,dst])
            np.add.at(counts,(src,dst,k,col%2),1)
            for u,v,j in set(zip(src,dst,col%2)):
                select=(src==u)&(dst==v)&(col%2==j)
                q=2*u+j
                deg=(a+90+180*j)%360
                delta=(terms[q,u]-terms[q,v])*w[:15]
                lead=z[q,u]-z[q,v]
                assert np.isclose(delta.sum(),lead,atol=1e-10,rtol=0)
                runner=np.sort(vals[select],axis=1)[:,-2]
                assert np.all(runner<z[q,v]) and np.all(vals[select].max(1)==z[q,v])
                events.append(dict(category=cat,source=names[u],winner=names[v],start=a,query=deg,
                    sha=sha[names[u],deg],thin=int(flags[u,(a//90+1+2*j)%4]),
                    accepted=select.sum(),exposed=opportunities[u,v],mate=z[q,u],top=z[q,v],
                    runner=runner.mean(),gap=z[q,v]-runner.mean(),lead=lead,
                    **{name:delta[idx].sum() for name,idx in GROUPS.items()}))
        assert (counts<=opportunities[:,:,None,None]).all()
        total=counts.sum((2,3))
        for u,v in zip(*np.where(total)):
            pairs.append(dict(category=cat,source=names[u],winner=names[v],accepted=total[u,v],
                 exposed=opportunities[u,v]*8,photos=(counts[u,v]>0).sum(),
                 starts=(counts[u,v].sum(1)>0).sum(),reverse=total[v,u]))
        summary.append(dict(category=cat,n=n,absent=8*n*(n-22),accepted=total.sum(),
            exposed=opportunities.sum()*8,sources=(total.sum(1)>0).sum(),winners=(total.sum(0)>0).sum(),
            pairs=(total>0).sum(),photos=(counts.sum(1)>0).sum(),photo_pairs=(counts>0).sum()))
    pairs.sort(key=lambda r:(-r['accepted'],r['source'],r['winner']))
    events.sort(key=lambda r:(-r['accepted'],r['query'],r['source'],r['winner']))
    assert sum(r['accepted'] for r in events)==sum(r['accepted'] for r in pairs)==2102
    assert sum(r['exposed'] for r in summary)==22*251432
    for r in pairs[:5]:
        ev=next(e for e in events if e['source']==r['source'] and e['winner']==r['winner'])
        print(r,ev['query'],ev['start'],ev['lead'])
    for name,data in [('spin-errors',summary),('spin-cues',events),('spin-pairs',pairs)]:
        save(ROOT/(name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
