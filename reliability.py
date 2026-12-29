"""From CameraLab with the pose_fold caches."""
import pickle
from sklearn.ensemble import HistGradientBoostingClassifier
from pose_fold import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
                       scores,evaluate,threadpool_limits,encoder,rotate,ANGLES)
from turn import pack


def quality(a,b):
    a,b=[x.reshape(-1,4,4).astype(float) for x in (a,b)]
    ok=(a[:,None,:,0]>0)&(b[None,:,:,0]>0)
    diff=np.log1p(abs(a[:,None]-b[None,:]))*ok[...,None]
    def summary(x):
        v=x[:,:,:1]>0
        n=v.sum(1)
        assert (n>0).all()
        mean=(x*v).sum(1)/n
        return np.hstack([mean,np.sqrt((((x-mean[:,None])*v)**2).sum(1)/n)])
    return np.dstack([ok,diff.reshape(len(a),len(b),16),
                      np.broadcast_to(summary(a)[:,None],ok.shape[:2]+(8,)),
                      np.broadcast_to(summary(b)[None],ok.shape[:2]+(8,))])


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    base=encoder(train)
    model={}
    for k,w in [('low',256),('sig',128)]:
        model[k+'_mean']=train[k].mean(0)
        model[k+'_proj']=np.random.default_rng(2026).normal(size=(len(model[k+'_mean']),w)).astype('f')
    def design(d):
        x=base(d)
        blob=pack(model,d,2)
        assert len(blob)==64*x.shape[1]
        g=np.frombuffer(blob,np.uint8).reshape(-1,64)[:,48:]
        v=quality(d['lab'][1::2],g)
        assert np.array_equal(v[:,:,:4].mean(2),x[:,:,14])
        return np.dstack([x,v])
    ob=read('pose-fold')
    assert len(ob['lab'])==1920
    blocks=[design(rotate(subset(ob,slice(960)) if s%90 else train,s)) for s in ANGLES]
    scale=StandardScaler().fit(blocks[0][:,:,:15].reshape(-1,15))
    pairs=np.concatenate([x[80*i:80*i+80,40*i:40*i+40] for x in blocks for i in range(6)])
    y=(np.arange(len(pairs))[:,None]%80//2==np.arange(40)).ravel()
    X=pairs.reshape(-1,51)
    assert len(X)==76800 and y.sum()==1920 and np.isfinite(X).all()
    cal=[design(fetch(ix[40:80])) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=design(fetch(order[i,80:]))
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=design(rotate(subset(oblique,ix) if angle%90 else d,angle))
    control={}
    rows=[]
    for arm in ['4','1','trees','quality']:
        if arm.isdigit():
            ref,=[r for r in table('pose-fold-fit') if r['fit']==arm and r['cal']=='1']
            w=np.array([float(ref['w'+str(i)]) for i in range(16)])
            size=len(pickle.dumps((scale,w),protocol=5))
            def predict(v):
                return np.dstack([(v[:,:,:15]-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])@w
        else:
            cols=15 if arm=='trees' else 51
            clf=HistGradientBoostingClassifier(max_iter=160,learning_rate=.06,max_leaf_nodes=7,
                max_depth=3,min_samples_leaf=40,l2_regularization=2,early_stopping=False,random_state=2026)
            clf.fit(X[:,:cols],y,sample_weight=np.where(y,20.,20./39))
            size=len(pickle.dumps(clf,protocol=5))
            def predict(v):
                return clf.decision_function(v[:,:,:cols].reshape(-1,cols)).reshape(v.shape[:2])
        block=[scores(predict(v),0) for v in cal]
        p=np.concatenate([s[m] for s,m,*_ in block])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in block),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        if arm.isdigit():
            assert float(ref['t'])==t and float(ref['h'])==h
        for key,v in test.items():
            group,cat,angle=key
            z=predict(v)
            s,mask,c,right,probe=scores(z,0)
            hits=(s[:,:44].max(2)>=t)&(c[:,:44]>=h)&right
            if arm=='4':
                control[key]=hits
            for row in evaluate(z,t,h):
                if arm.isdigit():
                    prior,=[r for r in table('pose-fold') if r['fit']==arm and r['cal']=='1' and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                n=1 if row['scope']=='first' else len(c)
                assert hits[:n].sum()==row['correct']
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,
                    cal_fp=(p>=t).sum(),head_bytes=size,ties=np.isneginf(c[:n]).sum(),
                    gained=(hits&~control[key])[:n].sum(),lost=(~hits&control[key])[:n].sum(),**row))
        print(arm,size,t,h,flush=True)
    assert len(rows)==176
    save(ROOT/'reliability.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
