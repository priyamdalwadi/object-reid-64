"""Learn binary random-projection residuals on category-disjoint panels."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
import torch.nn.functional as F
from time import perf_counter
from bitloss import inputs,normalize
from nuisance import (np,BASE,ROOT,save,csv,threadpool_limits,verify,simulate,report)
from hue import truth,logistic,gates,score,lru_cache
from rotation import read


def initial():
    m=read('log-base')
    return [m['low_proj'][:,:160].copy(),m['sig_proj'][:,:96].copy()]


def scales(aux):
    r=(aux[:,24:26].astype(float)-128)/127
    return np.sqrt((1+r)/2).clip(.5)


def train(bank,keep,mode,origin):
    if mode=='fixed':
        return origin,None
    dev='cuda'
    selected=[item for item in bank if item[1] in keep]
    cats=[item[1] for item in selected]
    n=max(len(item[2]) for item in selected)
    def padded(values):
        out=np.zeros((len(values),max(len(v) for v in values),values[0].shape[1]),'f')
        for i,v in enumerate(values):
            out[i,:len(v)]=v
        return torch.tensor(out,device=dev)
    count=torch.tensor([len(r[2]) for r in selected],device=dev)
    weights=torch.tensor([1/(len(keep)*cats.count(c)) for c in cats],device=dev)
    assert abs(float(weights.sum())-1)<1e-5
    scale=padded([scales(b[2]) for b in selected]).clamp_min(.5)
    en=[padded([b[3][j]['F'][0] for b in selected]) for j in range(2)]
    qu=[padded([b[3][j]['F'][1] for b in selected]) for j in range(2)]
    w=[torch.tensor(p,device=dev) for p in origin]
    delta=[torch.zeros_like(p,requires_grad=True) for p in w]
    radii=[.2*p.norm() for p in w]
    opt=torch.optim.Adam(delta,lr=.01)
    labels=torch.arange(2*n,device=dev)//2
    cols=torch.arange(n,device=dev)
    use=labels[None,:]<count[:,None]
    valid=cols[None,:]<count[:,None]
    wrong=use[:,:,None]&valid[:,None,:]&(labels[:,None]!=cols)
    kp=(count*2+9)//10
    kn=(count*2*(count-1)+99)//100
    pos_mask=torch.arange(2*n,device=dev)[None,:]<kp[:,None]
    neg_mask=torch.arange(2*n*n,device=dev)[None,:]<kn[:,None]
    def objective():
        total=0
        for j in range(2):
            p=w[j]+delta[j]
            pre=en[j]@p
            smooth=pre.tanh()
            bits=torch.where(pre>=0,1.,-1.)+(smooth-smooth.detach())
            q=F.normalize(qu[j]@p,dim=-1)
            v=(q@bits.transpose(1,2))/(p.size(1)**.5)
            total=total+.5*(v/scale[:,None,:,j]).clamp(-1,1)
        if mode=='ce':
            logits=(total/.07).masked_fill(~valid[:,None,:],-1e4)
            loss=F.cross_entropy(logits.transpose(1,2),labels.expand(len(cats),-1),reduction='none')
            return weights@((loss*use).sum(1)/(2*count))
        pos=total.gather(2,labels[None,:,None].expand(len(cats),-1,1)).squeeze(-1)
        pos=pos.masked_fill(~use,2).sort(dim=1,stable=True).values
        neg=total.masked_fill(~wrong,-2).flatten(1).sort(dim=1,descending=True,stable=True).values
        a=(F.softplus((.25-pos)/.07)*pos_mask).sum(1)/kp
        b=(F.softplus((neg-.25)/.07)*neg_mask).sum(1)/kn
        return weights@((a+b)*.5)
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        loss=objective()
        if step==0:
            first=loss.item()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for d,r in zip(delta,radii):
                d.mul_((r/d.norm().clamp_min(1e-12)).clamp_max(1))
    with torch.no_grad():
        last=objective().item()
        arrays=[(p+d).cpu().numpy() for p,d in zip(w,delta)]
    movement=[np.linalg.norm(v-p)/np.linalg.norm(p) for v,p in zip(arrays,origin)]
    assert max(movement)<.20001 and np.isfinite(last)
    return arrays,dict(mode=mode,categories=' '.join(keep),start=first,end=last,
                       dino=movement[0],sig=movement[1])


def encode(item,maps,mode):
    i,c,aux,f,x=item
    signs=[np.packbits(a['F'][0]@p>=0,axis=1) for a,p in zip(f,maps)]
    blob=np.hstack(signs+[aux]).tobytes()
    assert len(blob)==len(aux)*64
    r=np.frombuffer(blob,'u1').reshape(-1,64)
    assert np.array_equal(r[:,32:],aux)
    y=x.copy()
    stats=[]
    mate=np.eye(len(aux),dtype=bool).repeat(2,0)
    for j,(a,p) in enumerate(zip(f,maps)):
        code=r[:,:20] if j==0 else r[:,20:32]
        bit=np.unpackbits(code,axis=1).astype(float)
        old=np.unpackbits(a['S'][0],axis=1)
        q=normalize(a['F'][1]@p)
        v=q.astype(float)@(bit*2-1).T/np.sqrt(bit.shape[1])
        y[:,:,j]=(v/scales(r[:,32:])[:,j]).clip(-1,1)
        z=y[:,:,j]
        stats.append(dict(mode=mode,panel=i,category=c,branch=j,flips=(bit!=old).mean(),
                          density=bit.mean(),constant=int((np.ptp(bit,axis=0)==0).sum()),
                          clip=(abs(z)>=1).mean(),mate=z[mate].mean(),wrong=z[~mate].mean()))
        if mode=='fixed':
            assert np.array_equal(old,bit)
    if mode=='fixed':
        assert np.allclose(x,y,atol=1e-6,rtol=0)
    return y,stats


def run_mode(bank,mode,training,audit):
    cats=tuple(sorted({item[1] for item in bank}))
    start=perf_counter()
    origin=initial()

    @lru_cache(None)
    def maps(omit):
        keep=tuple(c for c in cats if c not in omit)
        assert len(keep)>=5
        p,row=train(bank,keep,mode,origin)
        if row:
            training.append(row)
        return p

    @lru_cache(None)
    def examples(i,omit):
        item=bank[i]
        assert item[0]==i and item[1] in omit
        x,_=encode(item,maps(omit),mode)
        u=np.arange(22,x.shape[1])
        return x[np.r_[np.arange(44),2*u+u%2],:22]

    @lru_cache(None)
    def head(omit):
        samples=[]
        for c in cats:
            if c in omit:
                continue
            indices=[a[0] for a in bank if a[1]==c]
            for i in indices:
                x=examples(i,omit|{c})
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                samples.append((x.reshape(-1,x.shape[2]),y.ravel(),w.ravel()/len(indices)))
        return logistic(tuple(map(np.concatenate,zip(*samples))),True)

    rows=[]
    for c in cats:
        inner=[]
        for i,b,*_ in bank:
            if b==c:
                continue
            omit=frozenset([c,b])
            s=score(examples(i,omit),head(omit))
            inner.append((s[:44],s[44:]))
        t,h=gates(inner,.5)
        omit=frozenset([c])
        for item in bank:
            i,b=item[:2]
            if b!=c:
                continue
            x,stats=encode(item,maps(omit),mode)
            audit.extend(stats)
            s=score(x,head(omit))
            rr,_,_=simulate(s,i,c,t,h)
            rows.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
        print(mode,c,maps.cache_info().currsize,round(perf_counter()-start,1),flush=True)
    counts=report(rows)
    assert maps.cache_info().currsize==92
    if mode=='fixed':
        verify(counts,'shape_clean','studio-summary.csv')
    return rows,counts


if __name__=='__main__':
    torch.manual_seed(2026)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    with threadpool_limits(1):
        bank=list(inputs())
        training=[]
        audit=[]
        rows=[]
        counts=[]
        for mode in ['fixed','ce','tail']:
            rr,out=run_mode(bank,mode,training,audit)
            rows.extend(rr)
            counts.extend(out)
        for name,data in [('summary',counts),('training',training),('audit',audit),('shifts',rows)]:
            save(ROOT/('learnbits-'+name+'.csv'),data)
