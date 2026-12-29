"""From CameraLab after edge_extract and neighbor_cache."""
from haar_ratio import (manifest,source_check,split,calibration,threadpool_limits,CATS,run,
                        read,np,ROOT,ANGLES,path,sha256,inputs,check,audit,save)
from edge_extract import pool
from aspect_byte import Short,features
from excluded_cache import grouped,table


def decode(buf):
    x=buf[:,21:23]
    return np.stack([x>>4,x&15],axis=-1).reshape(-1,4)


class Dual(Short):
    modes=('pad','dual')

    def __init__(self):
        with np.load(ROOT/'edge-haar.npz') as z:
            assert np.array_equal(z['sha'],[r['sha256'] for r in manifest()])
            self.tex=z['tex']

    def inputs(self,d,i):
        assert d['lab'].shape[1]==18
        return dict(d,lab=np.column_stack([d['lab'],self.tex[i]]))

    def reference(self,d,cat):
        return d

    def repack(self,d,pair,export,directions):
        super().repack(d,pair,export,directions)
        old,v=export[0]
        buf=np.frombuffer(old,'u1').reshape(-1,64).copy()
        a,b=d['lab'][::4,18:],d['lab'][2::4,18:]
        code=pool(a,b)[0]
        assert np.array_equal(code,pool(b,a)[0])
        buf[:,21:23]=16*code[:,::2]+code[:,1::2]
        blob=buf.tobytes()
        stored=np.frombuffer(blob,'u1').reshape(-1,64)
        assert len(blob)==64*len(a) and np.array_equal(decode(stored),code)
        export[0]=blob,v
        q=directions[-2][1][:,:168]
        q=q/np.linalg.norm(q,axis=1,keepdims=True)
        assert np.allclose(np.linalg.norm(q,axis=1),1)
        signs=np.unpackbits(stored[:,:21],axis=1).astype(float)*2-1
        for block in pair:
            block[:,:,0]=q@signs.T/np.sqrt(168)

    def add(self,entry,d,*args):
        super().add(entry,d,*args)
        entry[2]['texture']=d['lab'][1::2,18:].astype(float)

    def features(self,v,short):
        x=features(v,short)['margin_shape']
        (s,_,_,_,probe),_,y=v
        buf=np.frombuffer(y['blob'],'u1').reshape(-1,64)
        pad=buf.copy()
        pad[:,21:23]=0
        assert np.array_equal(x,features((v[0],v[1],dict(y,blob=pad.tobytes())),short)['margin_shape'])
        g=decode(buf).astype(float)
        q=y['texture'][2*probe+np.arange(probe.shape[1])%2]
        level=1+((q-128)*6/254+2)*14/3
        runner=(np.arange(len(s))[:,None]+np.argsort(-s,axis=2,kind='stable')[:,:,1])%len(s)
        def distance(i):
            ok=(q>0)&(g[i]>0)
            return np.log1p(np.where(ok,abs(level-g[i]),4)),ok
        a,m=distance(y['win'])
        b,n=distance(runner)
        return dict(pad_shape=x,dual_shape=np.dstack([x,a,np.where(m&n,a-b,0)]))


def fixed(cb,t):
    peak=np.full(240,-np.inf)
    for j,(s,m,c,right,probe) in enumerate(cb):
        eligible=s[:,44:].max(2)>=t
        np.maximum.at(peak,40*(j%6)+probe[:,44:][eligible],c[:,44:][eligible])
    h=np.nextafter(np.sort(peak)[-3],np.inf)
    assert (peak>=h).sum()<=2
    return t,h


def observe(fold,cat,cb,tests,cal,panels,mode):
    blocks=[tests[cat,a] for a in ANGLES]
    if mode=='pad':
        pending[cat,fold]=cb,blocks
        with np.load(inputs(cat,fold)) as old,np.load(path(cat,fold)) as prior:
            for j,(entry,v) in enumerate(zip(cal+[panels[cat,a] for a in ANGLES],cb+blocks)):
                g=old[f'buf{j}']
                assert sha256(g.tobytes()).hexdigest()==prior[f'order{j}']
                b=np.frombuffer(entry[2]['blob'],'u1').reshape(-1,64)
                check(v,len(g))
                assert np.array_equal(b[:,:21],g[:,:21]) and np.array_equal(b[:,23:],g[:,23:])
        return
    pc,pb=pending.pop((cat,fold))
    for a,b in zip(pc+pb,cb+blocks):
        assert all(np.array_equal(a[i],b[i]) for i in (0,1,3,4))
        assert np.isfinite(b[2]).all()
    oc,ob=read(cat,fold)
    methods=dict(original=(oc,ob),pad=(pc,pb),dual=(cb,blocks))
    gates={key:grouped(v[0])[2][-2:] for key,v in methods.items()}
    methods['fixed']=cb,blocks
    gates['fixed']=fixed(cb,gates['pad'][0])
    prev={}
    for arm,(_,views) in methods.items():
        t,h=gates[arm]
        out[cat,fold,arm]=views
        for angle,(s,m,c,right,probe) in zip(ANGLES,views):
            raw=s.max(2)>=t
            ok=raw&(c>=h)
            hit=ok[:,:44]&right
            err=ok[:,44:]
            prev[arm,angle]=hit,err,raw
            if arm=='fixed':
                assert np.array_equal(raw,prev['pad',angle][2])
            for scope,n in [('first',1),('all',len(s))]:
                row=dict(fold=fold,category=cat,start=angle,scope=scope,correct=hit[:n].sum(),
                    known=hit[:n].size,unknown=err[:n].sum(),absent=err[:n].size,
                    rank=right[:n].sum(),eligible=(right[:n]&raw[:n,:44]).sum(),
                    wrong=(ok[:n,:44]&~right[:n]).sum(),false_pairs=((s[:n]>=t)&m[:n]).sum(),
                    pairs=m[:n].sum())
                if arm=='original':
                    ref,=[r for r in archive if r['arm']=='excluded' and all(
                        r[k]==str(row[k]) for k in ['category','start','fold','scope'])]
                    assert all(str(val)==ref[k] for k,val in row.items())
                for target in ('original','pad'):
                    a,b,_=prev.get((target,angle),(hit,err,None))
                    for label,value in [('gained',hit&~a),('lost',~hit&a),('added',err&~b),('prevented',~err&b)]:
                        row[target+'_'+label]=value[:n].sum() if target!='pad' or arm!='original' else ''
                records.append(dict(row,arm=arm,t=t,h=h))
    print(cat,fold,'verified',flush=True)
    save(ROOT/'edge-haar.csv',records)


if __name__=='__main__':
    records,out,pending=[],{},{}
    archive=table('category-drop')
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        dual=Dual()
        expand=calibration(dual)
        for cat in CATS:
            run(cat,expand,fam,{},[],observe,matcher=dual,adapter=dual,variants=dual)
        assert len(records)==256 and not pending
        audit(out,'edge-haar',('original','pad','dual'))
