import torch
from torch import nn
from torch.nn import functional as F
from chroma_eval import batch,fitted
from stability import read,model,np,ROOT,save,score,measure,fit,report,threadpool_limits
from record64 import normalize

KEYS=['low','sig']


def head(d,m,arm):
    torch.manual_seed(2026)
    n=len(d['low'])
    ids=torch.arange(n,device='cuda')
    near=(ids[:,None]//4==ids//4)&(ids[:,None]!=ids)
    layers=nn.ModuleList([nn.Sequential(nn.Linear(768,32,bias=False),nn.Linear(32,768,bias=False)) for _ in KEYS]).cuda()
    for layer in layers:
        nn.init.zeros_(layer[1].weight)
    opt=torch.optim.AdamW(layers.parameters(),lr=.001)
    def inputs(data):
        return [F.normalize(torch.tensor(data[k]-m[k+'_mean'],device='cuda'),dim=-1) for k in KEYS]
    xs=inputs(d)
    ps=[torch.tensor(m[k+'_proj'][:,:w],device='cuda') for k,w in zip(KEYS,[160,96])]
    for step in range(0 if arm=='identity' else 100):
        opt.zero_grad()
        sims=[]
        reg=0
        for x,layer,p in zip(xs,layers,ps):
            a=F.normalize(x+layer(x),dim=-1).transpose(0,1)
            g=F.normalize(a[:6]+a[6:],dim=-1)
            q=torch.roll(a,-3,0)
            if arm=='aware':
                g=torch.tanh((1+step/25)*(g@p))
                reg=reg+.1*g.mean((0,1)).square().mean()
                g=F.normalize(g,dim=-1)
                q=F.normalize(q@p,dim=-1)
            sims.append(q@g.repeat(2,1,1).transpose(1,2))
        s=(sims[0]+sims[1])*5
        if arm in ('hard','aware'):
            index=s.masked_fill(~near,-torch.inf).argmax(2,keepdim=True)
            s=s+torch.zeros_like(s).scatter_(2,index,float(np.log(8)))
        loss=F.cross_entropy(s.flatten(0,1),ids.repeat(12))+reg
        loss.backward()
        opt.step()
    @torch.no_grad()
    def apply(data):
        a=dict(data)
        for x,layer,k in zip(inputs(data),layers,KEYS):
            a[k]=F.normalize(x+layer(x),dim=-1).cpu().numpy()+m[k+'_mean']
        return a
    return apply


def matrices(data,m,j,mask=None):
    x=batch(data,m,j)
    out=[x if mask is None else x[mask]]
    z=x.copy()
    for i,k in enumerate(KEYS):
        a=normalize(data[k][:,(j+np.arange(4)*3)%12]-m[k+'_mean'])
        z[:,:,i]=a[:,1::2].reshape(-1,768)@normalize(a[:,::2].mean(1)).T
    out.append(z if mask is None else z[mask])
    return np.stack(out)


def evaluate(a):
    return [(a[8*i:8*i+4,4*i:4*i+2],a[[8*i+4,8*i+7],4*i:4*i+2]) for i in range(35)]


def run():
    d=read('stability')
    d['hist']=np.load(ROOT/'chroma.npy')
    groups=[{k:v[i*140:(i+1)*140] for k,v in d.items()} for i in range(3)]
    rows=[]
    ix=np.arange(280)[:,None]//2
    local=ix//4==np.arange(140)//4
    y=np.tile((ix==np.arange(140))[local],12)
    for arm in ['identity','cosine','hard','aware']:
        rs=[[],[]]
        for i in range(3):
            tr,a,b=groups[(i+1)%3],groups[(i+2)%3],groups[i]
            m=model(tr)
            m['low_proj'][:,160:]=0
            m['sig_proj'][:,96:]=0
            f=head(tr,m,arm)
            tr,a,b=map(f,[tr,a,b])
            train=np.concatenate([matrices(tr,m,j,local) for j in range(12)],axis=1)
            for j,(x,cal,ev) in enumerate(zip(train,matrices(a,m,0),matrices(b,m,0))):
                p=fitted(x,y,False)
                t,g=fit(measure(evaluate(p(cal))),'joint')
                r=report(evaluate(p(ev)),t,g)
                rows.append(dict(arm=arm,bytes=[64,6176][j],group=i,t=t,g=g,**r))
                rs[j].append(r)
        for j,parts in enumerate(rs):
            total={k:sum(v[k] for v in parts) for k in r}
            rows.append(dict(arm=arm,bytes=[64,6176][j],group='pooled',t='',g='',**total))
            print(arm,j,total['correct'],total['unknown'],total['false_pairs'],total['rank'],flush=True)
    save(ROOT/'contrast.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
