"""Independent validation from CameraLab after freezing blend-manifest.csv."""
from margin_blend import (split,samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits,
                          train,verify,transform,update,rerank,calibration,features,design,Short,
                          separation,fit_extra,grouped)
from blend_pool import FOLD,CATS,candidates,sha,OUT
from quarter_final import read,subset
from opposite_extract import extract
from probe_offset_extract import extract as size
from pathlib import Path
import csv,io

GATES=[(3.505474031861064,10.627074298280752),(3.428563634870346,11.49816710881931)]


def load_inputs():
    payload=(OUT/'blend-manifest.csv').read_bytes()
    assert sha(payload)=='c257b5a911fa2462eeb95d7c862114e728237e83aa95798ae16913205b13dfdc'
    records=list(csv.DictReader(io.StringIO(payload.decode('ascii'))))
    assert records==table('blend-manifest')
    paths,pool=candidates()
    seen={sha(p.read_bytes()) for p in paths}
    owners={}
    ids=set()
    for cat in CATS:
        group=[r for r in records if r['category']==cat]
        names=[r['spin'] for r in group[::8]]
        assert len(names)==len(set(names)) and not ids.intersection(names)
        ids.update(names)
        assert names==[k for k in pool[cat] if k in names]
        assert [(r['spin'],int(r['degrees'])) for r in group]==[(k,i*45) for k in names for i in range(8)]
        for r in group:
            assert int(r['fold'])==FOLD[cat] and r['sha256'] not in seen
            assert owners.setdefault(r['sha256'],r['spin'])==r['spin']
    assert len(records)==8*len(ids)
    wh=np.array(list(map(size,records)))
    extract(records,'blend-new',allow_same_spin=True)
    d=read('blend-new')
    d['lab']=np.column_stack([d['lab'],wh])
    return records,d


def decisions(s,m,c,right,probe,t,h,n):
    assert np.isfinite(c).all() and np.isfinite(s).all()
    ids=(np.arange(n)[:,None]+np.arange(n))%n
    assert np.array_equal(probe,np.repeat(ids,2,axis=1))
    assert (np.sort(s,axis=2)[:,:,-1]>np.sort(s,axis=2)[:,:,-2]).all()
    winner=(np.arange(n)[:,None]+s.argmax(2))%n
    assert np.array_equal(right,winner[:,:44]==probe[:,:44])
    assert np.array_equal(m,probe[:,:,None]!=ids[:,None,:22])
    return (s.max(2)>=t)&(c>=h)


def run(observer=None):
    short=True
    if observer is None:
        records,d=load_inputs()
    logs=[]
    affected={}
    expand=calibration()
    checks=[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels,sample in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Short(),cal_views=expand,expose=True):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,[],products=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        blocks=[features(v,short) for v in source+target]
        extra={key:np.vstack([b[key].reshape(-1,b[key].shape[-1]) for b in blocks]) for key in blocks[0] if key.startswith(('rank','margin'))}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra,fit_extra)
        gap,origin,_=regression(list(map(separation,source)),list(map(separation,target)),.1,True)
        assert np.array_equal(mu,origin)
        t,h=GATES[fold]
        key='margin_shape'
        _,mean,std=secondary[key]
        slopes=.75*secondary[key,1]+.25*secondary[key,.5]
        def infer(entry):
            assert len(entry[2]['blob'])==64*len(entry[0][0])
            config=primary['all96_scaled_secondary']
            (s,m,c,right,probe),xq,_=update(entry,config,mu,maps['both'])
            deltas=features(rerank(entry,config)[0],True)
            a=np.dstack([transform(xq,mn,sd,'spread'),(deltas[key]-mean)/std])
            b=design(a,'add')
            b[:,:,:34]=xq
            x=entry[1]
            idx=2*probe+np.arange(len(x))%2
            return s,m,c+b@slopes-.5*((x-origin)@gap['both'])[idx,1],right,probe
        assert grouped(list(map(infer,cal)))[2][-2:]==(t,h)
        for (cat,start),entry in panels.items():
            s,m,c,right,probe=infer(entry)
            ok=decisions(s,m,c,right,probe,t,h,len(s))
            for scope,n in [('first',1),('all',len(s))]:
                prior,=[r for r in table('margin-blend') if r['arm']=='mix0.25' and r['scope']==scope
                    and r['category']==cat and int(r['fold'])==fold and int(r['start'])==start]
                for col,v in dict(correct=(ok[:n,:44]&right[:n]).sum(),unknown=ok[:n,44:].sum(),
                            wrong=(ok[:n,:44]&~right[:n]).sum(),false_pairs=(s[:n][m[:n]]>=t).sum()).items():
                    assert int(prior[col])==v
        print('Reproduced fold',fold,flush=True)
        if observer is not None:
            observer(fold,sample,infer,t,h)
            continue
        for cat in CATS:
            if FOLD[cat]!=fold:
                continue
            ix=np.array([i for i,r in enumerate(records) if r['category']==cat],int).reshape(-1,8)
            n=len(ix)
            if n<23:
                continue
            near=np.array([int(records[i]['near']) for i in ix[:,0]],bool)
            for j in range(4):
                order=ix[:,(j+2*np.arange(4))%8].ravel()
                entry=sample(subset(d,order),blind=True)
                assert set(entry[2])=={'query','blob','raw','secondary','fields','pair','win','clipped'}
                s,m,c,right,probe=infer(entry)
                ok=decisions(s,m,c,right,probe,t,h,n)
                for scope,end in [('first',1),('all',n)]:
                    for clean in [0,1]:
                        mask=~near[probe[:end]] if clean else np.ones_like(ok[:end])
                        a,b=mask[:,:44],mask[:,44:]
                        hit=ok[:end,:44]&right[:end]&a
                        err=ok[:end,44:]&b
                        affected.setdefault((cat,scope,clean),set()).update(probe[:end,44:][err])
                        pair=m[:end]&mask[:,:,None]
                        logs.append(dict(fold=fold,category=cat,objects=n,start=45*j,scope=scope,
                            exclude_near=clean,correct=hit.sum(),known=a.sum(),unknown=err.sum(),
                            absent=b.sum(),false_pairs=(s[:end][pair]>=t).sum(),pairs=pair.sum(),
                            wrong=(ok[:end,:44]&~right[:end]&a).sum(),plus=hit[:,::2].sum(),
                            minus=hit[:,1::2].sum(),offenders=len(set(probe[:end,44:][err]))))
    if observer is not None:
        return
    for row in logs:
        row['panel_offenders']=len(affected[row['category'],row['scope'],row['exclude_near']])
    assert len(logs)==16*sum(sum(r['category']==cat for r in records)>=23*8 for cat in CATS)
    save(ROOT/'blend-transfer.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
