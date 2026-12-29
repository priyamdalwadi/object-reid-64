"""Run from CameraLab after identity_budget."""
from aspect_byte import (split,samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits,
                        train,verify,transform,update,rerank,calibration,features,design,Short,
                        separation,solve)
from identity_budget import grouped,count

from margin_blend import fit_extra
from opposite_pool import groups
from pathlib import Path
import gzip,json

CATS=['LIGHT_FIXTURE','PILLOW','PLANTER','STOOL_SEATING']
SIZES=[dict(zip(CATS,v)) for v in [(61,61,39,34),(61,60,38,33)]]


def source_check():
    ids=set(sum(groups(),[]))
    seen=set()
    for path in Path('abo/listings/metadata').glob('*.gz'):
        for line in gzip.open(path):
            if b'spin_id' in line:
                d=json.loads(line)
                if d['spin_id'] in ids:
                    assert d['product_type'][0]['value'] in ('CHAIR','SOFA','LAMP','TABLE')
                    seen.add(d['spin_id'])
    assert len(ids)==732 and ids==seen


def run(omit,expand,fam,results,audit,observe=None,projection=None,matcher=None,adapter=None,variants=None):
    short=True
    modes=('margin',) if variants is None else variants.modes
    describe=features if variants is None else variants.features
    checks=[]
    print('exclude',omit,flush=True)
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        keep=set(CATS)-{omit}
        assert set(views)=={(cat,j) for cat in keep for j in (0,45,90,135)}
        assert len(target)==len(views)
        expected=sum(SIZES[1-fold][cat] for cat in keep)
        assert all(len(b)==4*expected for b in args[1].values())
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
        assert len(labels)==expected*8
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Short() if matcher is None else matcher,cal_views=expand,adapter=adapter,omit=omit,projection=projection):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,[],products=True,scaled_only=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        blocks=[describe(v,short) for v in source+target]
        extra={key:np.vstack([b[key].reshape(-1,b[key].shape[-1]) for b in blocks]) for key in blocks[0] if key in [mode+'_shape' for mode in modes]}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra,fit_extra)
        gap,origin,_=regression(list(map(separation,source)),list(map(separation,target)),.1,True)
        assert np.array_equal(mu,origin)
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),describe(rerank(v,primary[name])[0],short))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in modes:
                for mix in [.25]:
                    key=mode+'_shape'
                    _,mean,std=secondary[key]
                    left,right_param=secondary[key,1],secondary[key,.5]
                    slopes=(1-mix)*left+mix*right_param
                    def predict(v,entry):
                        (s,m,c,right,probe),xq,_,deltas=v
                        a=np.dstack([transform(xq,mn,sd,'spread'),(deltas[key]-mean)/std])
                        b=design(a,'add')
                        b[:,:,:34]=xq
                        x=entry[1]
                        shift=(x-origin)@gap['both']
                        idx=2*probe+np.arange(len(x))%2
                        confidence=c+b@slopes-.5*shift[idx,1]
                        base=c-.5*shift[idx,1]
                        assert np.allclose(confidence,(1-mix)*(base+b@left)+mix*(base+b@right_param),rtol=0,atol=1e-10)
                        return s,m,confidence,right,probe
                    tests={k:predict(v,panels[k]) for k,v in data.items()}
                    cb=[predict(v,e) for v,e in zip(training,cal)]
                    if observe:
                        if variants is None:
                            observe(fold,omit,cb,tests,cal,panels)
                        else:
                            observe(fold,omit,cb,tests,cal,panels,mode)
                        continue
                    arm={0:'margin_add_id2',1:'margin_add_id2_x0.5'}.get(mix,'mix'+str(mix))
                    hits,neg,raw,t,h=grouped(cb)[2]
                    check=count(((i%6,v) for i,v in enumerate(cb)),t,h)
                    assert check[:3]==(hits,-neg,-raw) and check[3]<=2
                    if not omit:
                        g,=[row for row in table('margin-blend-audit') if row['arm']==arm and
                            int(row['fold'])==fold and row['role']=='cal']
                        assert (t,h)==(float(g['t']),float(g['h']))
                    audit.append(dict(fold=fold,omit=omit or 'none',products=len(labels)//8,
                        bank=len(labels)//2,refs=36 if omit else 48,source_mass=126,target_mass=126,
                        correct=hits,unknown=-neg,false_pairs=-raw,t=t,h=h))
                    for (cat,start),(s,m,c,right,probe) in tests.items():
                        assert len(s)==SIZES[fold][cat] and len(panels[cat,start][2]['blob'])==64*len(s)
                        ok=(s.max(2)>=t)&(c>=h)
                        hit=ok[:,:44]&right
                        err=ok[:,44:]
                        results[fold,cat,start,omit]=hit,err,right,(s.max(2)[:,:44]>=t)&right,ok[:,:44]&~right,(s>=t)&m,m


def report(results):
    rows=[]
    for fold in range(2):
        for i,cat in enumerate(CATS):
            for angle in (0,45,90,135):
                def get(ex):
                    return results[fold,cat,angle,ex]
                old,bad=get(None)[:2]
                nextcat=CATS[(i+1)%4]
                match,other=get(nextcat)[:2]
                for arm,ex in [('full',None),('matched',nextcat),('excluded',cat)]:
                    hit,err,right,eligible,wrong,passed,m=get(ex)
                    for scope,n in [('first',1),('all',len(hit))]:
                        row=dict(fold=fold,category=cat,start=angle,scope=scope,arm=arm,omit=ex or 'none',
                            correct=hit[:n].sum(),known=hit[:n].size,unknown=err[:n].sum(),absent=err[:n].size,
                            rank=right[:n].sum(),eligible=eligible[:n].sum(),wrong=wrong[:n].sum(),
                            false_pairs=passed[:n].sum(),pairs=m[:n].sum())
                        if not ex:
                            prior,=[r for r in table('margin-blend') if r['arm']=='mix0.25' and r['scope']==scope
                                and int(r['fold'])==fold and r['category']==cat and int(r['start'])==angle]
                            assert all(str(v)==prior[k] for k,v in row.items() if k in prior and k!='arm')
                        for label,a,b in [('full',old,bad),('matched',match,other)]:
                            row[label+'_gained']=(hit&~a)[:n].sum()
                            row[label+'_lost']=(a&~hit)[:n].sum()
                            row[label+'_added']=(err&~b)[:n].sum()
                            row[label+'_prevented']=(~err&b)[:n].sum()
                        rows.append(row)
    assert len(rows)==192
    save(ROOT/'category-drop.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        results,audit={},[]
        expand=calibration()
        for omit in [None]+CATS:
            run(omit,expand,fam,results,audit)
            print(audit[-2:],flush=True)
        report(results)
        save(ROOT/'category-drop-audit.csv',audit)
