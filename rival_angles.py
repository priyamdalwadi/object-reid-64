"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


from rival_fields import rivals
from pose_fold import groups,rotate,read,subset,csv,Path
from probe_offset_extract import extract,cv2,ThreadPoolExecutor


def calibration(adapter=None):
    keys=sum(groups(),[])
    names=[keys[i] for i in split()[0][:,40:80].ravel()]
    with Path('abo/pose-fold-manifest.csv').open() as f:
        records=list(csv.DictReader(f))[960:]
    assert [(r['spin'],int(r['degrees'])) for r in records]==[
        (k,a) for k in names for a in [45,135,225,315]]
    assert len(set(names))==240
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as pool:
        wh=np.array(list(pool.map(extract,records)))
    d=subset(read('pose-fold'),slice(960,None))
    d['lab']=np.column_stack([d['lab'],wh])
    if adapter is not None:
        d=adapter.inputs(d,np.arange(6024,6984))
    oblique=[subset(d,slice(i,i+160)) for i in range(0,960,160)]
    def expand(cal):
        return cal+oblique+[rotate(v,90) for v in cal+oblique]
    return expand


def run():
    prefix='rival-angles'
    expand=calibration()
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Both(),cal_views=expand):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,[],products=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        blocks=list(map(rivals,source+target))
        extra={key:np.vstack([b[key].reshape(-1,30) for b in blocks]) for key in blocks[0]}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra)
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),rivals(rerank(v,primary[name])[0]))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in ['spread','top1','top3']:
                base='all96_scaled_spread_1' if mode=='spread' else mode
                def adjust(v):
                    (s,m,c,right,probe),xq,_,deltas=v
                    a=transform(xq,mn,sd,'spread')
                    a[:,:,:34]=xq
                    if mode=='spread':
                        slopes=secondary[mode]
                    else:
                        slopes,mean,std=secondary[mode]
                        a=np.dstack([a,(deltas[mode]-mean)/std])
                    return s,m,c+a@slopes,right,probe
                tests={k:adjust(v) for k,v in data.items()}
                blocks=list(map(adjust,training))
                assert len(blocks)==24 and all(len(b[0])==40 for b in blocks)
                for count,div in [(1,500),(4,500),(4,1000),(4,2000)]:
                    arm=base if count==1 else base+'_'+str(div)
                    gs.observe(fold,arm,blocks[:6*count],tests,count,div)
                    gate=gs.audit[-2]
                    failed=set()
                    for j,(s,_,c,_,probe) in enumerate(blocks[:6*count]):
                        bad=((s.max(2)>=gate['t'])&(c>=gate['h']))[:,44:]
                        failed.update((j%6,int(i)) for i in probe[:,44:][bad])
                    seen=set()
                    for k,(s,m,c,right,probe) in tests.items():
                        ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                        hit=ok[:,:44]&right
                        err=ok[:,44:]
                        key=k
                        if count==1:
                            before[key]=hit,err,s,right
                        oldhit,olderr,raw,rank=before[key]
                        assert len(panels[k][2]['blob'])==64*len(s)
                        assert np.array_equal(raw,s) and np.array_equal(rank,right)
                        seen.update((k[0],int(i)) for i in probe[:,44:][err])
                        changed=data[k][2]
                        for h in [0,1]:
                            a,b=changed[:,:44]==h,changed[:,44:]==h
                            logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],switched=h,score_sd=s.std(),
                                known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                                correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                                unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
                    gate.update(cal_products=len(failed),test_products=len(seen))
                    gs.audit[-1].update(cal_products='',test_products='')
    save(ROOT/f'{prefix}-fit.csv',checks)
    for control in ['all96_scaled_spread_1','top1','top3']:
        old=[r for r in table('rival-fields') if r['arm']==control]
        new=[r for r in gs.rows if r['arm']==control]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==768 and len(gs.audit)==48
    for a in gs.audit:
        if a['role']=='hindsight':
            rows=[r for r in gs.rows if r['scope']=='all' and r['fold']==a['fold'] and r['arm']==a['arm']]
            def total(key):
                return sum(r[key] for r in rows)
            assert all(total(k)==a[k] for k in ['known','absent','pairs'])
            if total('unknown')<=a['budget'] and total('false_pairs')<=a['cap']:
                assert total('correct')<=a['correct']
    save(ROOT/f'{prefix}.csv',gs.rows)
    save(ROOT/f'{prefix}-audit.csv',gs.audit)
    save(ROOT/f'{prefix}-paired.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
