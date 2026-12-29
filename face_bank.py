"""Run from CameraLab after neighbor_cache."""
from haar_ratio import (source_check,split,calibration,threadpool_limits,CATS,run,read,
                        np,ROOT,ANGLES,path,sha256,inputs,check,audit,save)
from excluded_cache import grouped,table
from bit_margin import normalize,softmax,FIELDS,project
from aspect_byte import Short
from time import perf_counter


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.isfinite(norm).all() and norm.min()>1e-6
    return x/norm


def correct(z,bank):
    bits=2.*(z>=0)-1
    w=softmax((bits@bank.T)/(np.sqrt(z.shape[-1])*.05),axis=1)
    return unit(z-.5*w@bank),w


class Face(Short):
    def __init__(self,arm,cat):
        self.arm,self.cat=arm,cat

    def bind(self,fold,model,bank,views):
        assert {c for c,a in views}==set(CATS)-{self.cat}
        self.bank,self.model=bank,model
        self.runtime=0.
        self.count=0
        self.minimum=10.
        self.mass={}
        for k,_,width in FIELDS:
            x=np.vstack([v[k] for (_,a),v in views.items() if a==0])
            assert np.array_equal(normalize(project(model,k,x)[:,:width]).astype(float),bank[k])
            _,w=correct(bank[k],bank[k])
            self.mass[k]=w.reshape(len(w),-1,4).sum(2)[np.arange(len(w)),np.arange(len(w))//4].mean()

    def repack(self,d,pair,export,directions):
        super().repack(d,pair,export,directions)
        old,v=export[0]
        buf=np.frombuffer(old,'u1').reshape(-1,64).copy()
        self.count+=len(buf)
        agree=[]
        for i,(k,start,width) in enumerate(FIELDS):
            mark=perf_counter()
            z=normalize(project(self.model,k,d[k][::2])[:,:width]).astype(float)
            def encode(x):
                if self.arm=='separate':
                    x=correct(x,self.bank[k])[0]
                mean=(x[::2]+x[1::2])/2
                self.minimum=min(self.minimum,np.linalg.norm(mean,axis=1).min())
                y=unit(mean)
                if self.arm=='unit':
                    y=correct(y,self.bank[k])[0]
                return np.packbits(y>=0,axis=1)
            code=encode(z)
            self.runtime+=perf_counter()-mark
            assert np.array_equal(code,encode(z.reshape(-1,2,width)[:,::-1].reshape(-1,width)))
            agree.append((z[::2]*z[1::2]).sum(1))
            length=23 if i==0 else 16
            buf[:,start:start+length]=code[:,:length]
        self.cos=np.mean(agree,axis=0)
        blob=buf.tobytes()
        assert len(blob)==64*len(buf)
        export[0]=blob,v
        b=np.frombuffer(blob,'u1').reshape(-1,64)
        for i,(a,end) in enumerate([(0,23),(32,48)]):
            bits=np.unpackbits(b[:,a:end],axis=1)*2.-1
            q=unit(directions[-2+i][1][:,:bits.shape[1]])
            for p in pair:
                p[:,:,i]=q@bits.T/np.sqrt(bits.shape[1])

    def add(self,entry,*args):
        super().add(entry,*args)
        entry[2]['agreement']=self.cos


def observe(fold,cat,cb,tests,cal,panels):
    blocks=[tests[cat,a] for a in ANGLES]
    oc,ob=read(cat,fold)
    changed=np.zeros(2,int)
    n=0
    with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as prior:
        for j,(e,v) in enumerate(zip(cal+[panels[cat,a] for a in ANGLES],cb+blocks)):
            g=z[f'buf{j}']
            assert sha256(g.tobytes()).hexdigest()==prior[f'order{j}']
            check(v,len(g))
            b=np.frombuffer(e[2]['blob'],'u1').reshape(-1,64)
            assert np.array_equal(b[:,23:32],g[:,23:32]) and np.array_equal(b[:,48:],g[:,48:])
            assert np.array_equal(e[2]['query'],z[f'q{j}'][:,:320])
            if j>=24:
                n+=len(b)
                for i,(l,r) in enumerate([(0,23),(32,48)]):
                    changed[i]+=int(np.unpackbits(b[:,l:r]^g[:,l:r]).sum())
    stats.append(dict(category=cat,fold=fold,arm=arm,records=n,dino_flips=changed[0],sig_flips=changed[1],
        min_norm=model.minimum,bank=len(model.bank['sig']),dino_self=model.mass['low'],
        sig_self=model.mass['sig'],timed_records=model.count,seconds=model.runtime))
    for name,training,views in [('base',oc,ob),(arm,cb,blocks)]:
        if name=='base' and arm=='separate':
            continue
        t,h=grouped(training)[2][-2:]
        outputs[cat,fold,name]=views
        for a,(s,m,c,right,probe) in zip(ANGLES,views):
            sim=panels[cat,a][2]['agreement'][probe]
            ok=(s.max(2)>=t)&(c>=h)
            known=~m.all(2)
            rank=np.pad(right,((0,0),(0,len(s)*2-44)))
            hit=ok&rank
            err=ok&~known
            key=cat,fold,a
            if name!='separate':
                saved[key,name]=hit,err,sim
            for scope,n in [('first',1),('all',len(s))]:
                for level in ['all','low','high']:
                    use={'all':np.ones_like(ok),'low':sim<.5,'high':sim>=.5}[level]
                    use[n:]=False
                    def count(x):
                        return (use&x).sum()
                    row=dict(category=cat,fold=fold,start=a,scope=scope,known=count(known),
                        correct=count(hit),rank=count(rank),wrong=count(ok&known&~rank),
                        eligible=count(rank&(s.max(2)>=t)),unknown=count(err),absent=count(~known),
                        pairs=m[use].sum(),false_pairs=((s>=t)&m)[use].sum())
                    if name=='base' and level=='all':
                        ref,=[r for r in prior_rows if r['arm']=='excluded' and all(
                            str(row[k])==r[k] for k in ['category','fold','start','scope'])]
                        assert all(str(val)==ref[k] for k,val in row.items())
                    for cmp in ['base','unit']:
                        oh,oe,os=saved.get((key,cmp),(hit,err,sim))
                        assert np.array_equal(sim,os)
                        for kind,z in [('gain',hit&~oh),('loss',oh&~hit),('added',err&~oe),('prevented',oe&~err)]:
                            row[cmp+'_'+kind]=count(z) if cmp!='unit' or name!='base' else ''
                    rows.append(dict(row,arm=name,agreement=level,t=t,h=h))
    print(cat,fold,arm,flush=True)
    save(ROOT/'face-bank.csv',rows)
    save(ROOT/'face-bank-stats.csv',stats)


if __name__=='__main__':
    prior_rows=table('category-drop')
    saved,outputs,rows,stats={},{},[],[]
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        expand=calibration()
        for cat in CATS:
            for arm in ['unit','separate']:
                model=Face(arm,cat)
                run(cat,expand,fam,{},[],observe,matcher=model)
        assert len(rows)==576 and len(stats)==16
        audit(outputs,'face-bank',('base','unit','separate'))
