"""Run from CameraLab after neighbor_cache."""
from excluded_cache import (CATS,read,path,source_check,split,calibration,run,ANGLES,table,
                            threadpool_limits,np,ROOT,sha256,grouped,check)
from neighbor_cache import inputs
from aspect_byte import Short,save
from dual_gate import normalize,moments,metric
from scipy.special import softmax


class Budget(Short):
    def __init__(self,arm):
        self.arm=arm

    def projection(self,fold,omit,transforms,model,train,refs,views):
        assert set(refs)==set(CATS)-{omit}=={c for c,a in views}
        self.mu=model['sig_mean']
        def pool(xs):
            return np.average([moments(normalize((v-self.mu).astype(float))) for v in xs],
                              axis=0,weights=list(map(len,xs)))
        a=pool(list(np.split(train['sig'],6))+[r['sig'] for r in refs.values()])
        b=pool([v['sig'] for v in views.values()])
        lam,u,_=metric(*((a+b)/2))
        root=(u*np.sqrt(lam))@u.T
        def make(seed,n):
            p=np.random.default_rng(seed).normal(size=(len(root),n)).astype('f')
            return (root@p).astype('f')
        old=transforms[fold,'blend','sig']
        assert np.allclose(make(2026,128),old,atol=1e-5)
        self.p=make(2027,64)
        assert not np.array_equal(self.p,old[:,:64])
        bank=np.vstack([d['sig'] for (_,angle),d in views.items() if angle==0])
        self.bank=self.project(bank)

    def project(self,x):
        return normalize(normalize(x-self.mu)@self.p).astype(float)

    def encode(self,x):
        y=normalize(x-self.mu).reshape(-1,2,len(self.mu)).mean(1)+self.mu
        z=self.project(y)
        w=softmax(((2.*(z>=0)-1)@self.bank.T)/.4,axis=1)
        return np.packbits(z-.5*w@self.bank>=0,axis=1)

    def repack(self,d,pair,export,directions):
        super().repack(d,pair,export,directions)
        old,v=export[0]
        buf=np.frombuffer(old,'u1').reshape(-1,64).copy()
        buf[:,15:23]=0
        if self.arm=='extra':
            x=d['sig'][::2]
            buf[:,15:23]=self.encode(x)
            rev=x.reshape(len(buf),2,-1)[:,::-1].reshape(x.shape)
            assert np.array_equal(self.encode(rev),buf[:,15:23])
        blob=buf.tobytes()
        assert len(blob)==64*len(buf)
        export[0]=blob,v
        stored=np.frombuffer(blob,'u1').reshape(-1,64)
        def sim(q,code):
            z=normalize(q)
            bits=np.unpackbits(code,axis=1)*2.-1
            assert np.allclose(np.linalg.norm(z,axis=1),1)
            return z@bits.T/np.sqrt(bits.shape[1])
        low=sim(directions[-2][1][:,:120],stored[:,:15])
        sig=sim(directions[-1][1],stored[:,32:48])
        assert np.allclose(sig,pair[0][:,:,1])
        if self.arm=='extra':
            z=self.project(d['sig'][1::2])
            w=softmax((z@self.bank.T)/.05,axis=1)
            sig=(2*sig+sim(z-.5*w@self.bank,stored[:,15:23]))/3
        for p in pair:
            p[:,:,0]=low
            if self.arm=='extra':
                p[:,:,1]=sig


def observe(fold,cat,cb,tests,cal,panels):
    oc,ob=read(cat,fold)
    blocks=[tests[cat,a] for a in ANGLES]
    with np.load(inputs(cat,fold)) as prior,np.load(path(cat,fold)) as cache:
        strata=[]
        for j,(v,e) in enumerate(zip(cb+blocks,cal+[panels[cat,a] for a in ANGLES])):
            g=prior[f'buf{j}']
            assert sha256(g.tobytes()).hexdigest()==cache[f'order{j}']
            check(v,len(g))
            b=np.frombuffer(e[2]['blob'],'u1').reshape(-1,64)
            assert np.array_equal(g[:,:15],b[:,:15]) and np.array_equal(g[:,23:],b[:,23:])
            assert bool(b[:,15:23].any())==(arm=='extra')
            if j>=24:
                idx=2*v[-1]+np.arange(2*len(g))%2
                strata.append(2*(prior[f'q{j}'][idx,-1]<-1)+(g[v[-1],23]/42.5-3<-1))
    for mode,calib,values in [('original',oc,ob),(arm,cb,blocks)]:
        if mode=='original' and arm=='extra':
            continue
        hits,neg,raw,t,h=grouped(calib)[2]
        for start,(s,m,c,right,probe),thin in zip(ANGLES,values,strata):
            ok=(s.max(2)>=t)&(c>=h)
            known=~m.all(2)
            rank=np.pad(right,((0,0),(0,len(s)*2-44)))
            hit=rank&ok
            err=ok&~known
            key=fold,cat,start
            if mode=='original':
                original[key]=hit,err,rank
            oh,oe,orr=original[key]
            for scope,n in [('first',1),('all',len(s))]:
                for level in [-1,0,1,2,3]:
                    mask=(thin==level) if level>=0 else np.ones_like(ok)
                    mask[n:]=False
                    def num(x):
                        return (mask&x).sum()
                    row=dict(fold=fold,category=cat,start=start,scope=scope,known=num(known),
                         absent=num(~known),pairs=m[mask].sum(),false_pairs=((s>=t)&m)[mask].sum(),
                         correct=num(hit),unknown=num(err),wrong=num(known&ok&~rank),rank=num(rank),
                         eligible=num(rank&(s.max(2)>=t)))
                    if mode=='original' and level==-1:
                        ref,=[r for r in archive if r['arm']=='excluded' and all(
                            r[k]==str(row[k]) for k in ('fold','category','start','scope'))]
                        assert all(str(val)==ref[k] for k,val in row.items())
                    rows.append(dict(row,arm=mode,thin=level,t=t,h=h,gained=num(hit&~oh),
                        lost=num(~hit&oh),added=num(err&~oe),prevented=num(~err&oe),
                        rank_gain=num(rank&~orr),rank_loss=num(~rank&orr)))
    print(cat,fold,arm,flush=True)
    save(ROOT/'sig-budget.csv',rows)


if __name__=='__main__':
    rows,original=[],{}
    archive=table('category-drop')
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        expand=calibration()
        for cat in CATS:
            for arm in ('pad','extra'):
                b=Budget(arm)
                run(cat,expand,fam,{},[],observe,projection=b.projection,matcher=b)
        assert len(rows)==960
