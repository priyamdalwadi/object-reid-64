"""Train diagonal gains while keeping the existing 64-byte codec and verifier."""
from pose_fold import (split,coverage,table,read,subset,datasets,np,save,ROOT,
                       StandardScaler,scores,evaluate,threadpool_limits,encoder,rotate,ANGLES)
from look_data import pack,compare
from record64 import normalize
import torch
import torch.nn.functional as F

KEYS=['low','sig']


def run():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    base=encoder(train)
    scale=StandardScaler().fit(base(train).reshape(-1,15))
    ref,=[r for r in table('lookalikes-fit') if r['arm']=='smooth']
    w=np.array([float(ref['w'+str(i)]) for i in range(16)])
    model=dict(mean=scale.mean_,scale=scale.scale_,weights=w[:-1],offset=w[-1])
    for k,width in zip(KEYS,[256,128]):
        model[k+'_mean']=train[k].mean(0)
        model[k+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    def deploy(g):
        m=model.copy()
        for k,v in zip(KEYS,g):
            m[k+'_proj']=v[:,None]*model[k+'_proj']
        return m
    def predict(d,m):
        blob=pack(m,d,2)
        assert len(blob)==64*(len(d['lab'])//4)
        x=compare(m,blob,subset(d,slice(1,None,2)))[1]
        assert (x[:,:,14]>0).all()
        if m is model:
            assert np.array_equal(x,base(d))
        return np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])@w

    cal=[fetch(ix[40:80]) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    rows=[]
    def report(arm,m):
        blocks=[scores(predict(d,m),0) for d in cal]
        p=np.concatenate([s[mask] for s,mask,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for (group,cat,angle),d in test.items():
            z=predict(d,m)
            for row in evaluate(z,t,h):
                if arm=='base':
                    prior,=[r for r in table('pose-fold') if r['fit']==r['cal']=='1' and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(v)==prior[k] for k,v in row.items())
                    assert t==.08585870779414241 and h==6.663939191081735
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
    report('base',model)
    print('baseline reproduced',flush=True)
    aux=subset(read('pose-fold'),slice(960))
    data=[rotate(aux if a%90 else train,a) for a in ANGLES]
    truth=torch.arange(80)//2
    bank=[]
    for d in data:
        idx=np.arange(6)[:,None,None]*80+np.arange(80)[None,:,None]
        col=np.arange(6)[:,None,None]*40+np.arange(40)[None,None,:]
        v=base(d)[idx,col]
        offset=((v[:,:, :,2:]-scale.mean_[2:])/scale.scale_[2:])@w[2:-1]+w[-1]
        fields=[torch.from_numpy(offset)]
        for k in KEYS:
            mu=model[k+'_mean']
            pooled=normalize(d[k][::2]-mu).reshape(240,2,768).mean(1)+mu
            fields.extend([torch.from_numpy(normalize(pooled-mu)),
                           torch.from_numpy(normalize(d[k][1::2]-mu))])
        bank.append(fields)
    logs=[]
    for n in [1,4]:
        offset,*vec=[torch.stack(v) for v in zip(*bank[:n])]
        for gap in [False,True]:
            arm=('gap' if gap else 'max')+str(n)
            param=torch.zeros(2,768,requires_grad=True)
            opt=torch.optim.Adam([param],lr=.02)
            for step in range(61):
                opt.zero_grad()
                gain=param.exp()
                z=offset
                bits=[]
                for j,k in enumerate(KEYS):
                    p=gain[j,:,None]*torch.from_numpy(model[k+'_proj'])
                    # Force identical sign tests to the NumPy deployment path.
                    g,q=vec[2*j:2*j+2]
                    a=g@p
                    signs=torch.from_numpy(np.stack([v.numpy()@p.detach().numpy()>=0 for v in g]))
                    bits.append(signs)
                    soft=a.tanh()
                    y=signs.float()*2-1+(soft-soft.detach())
                    u=F.normalize(q@p,dim=-1).reshape(n,6,80,-1)
                    b=y.reshape(n,6,40,-1)
                    sim=(u.double()@b.double().transpose(-1,-2))/np.sqrt(p.shape[1])
                    z=z+(sim-scale.mean_[j])*w[j]/scale.scale_[j]
                pos=z[:,:,torch.arange(80),truth]
                neg=z.masked_fill(truth[:,None]==torch.arange(40),-torch.inf)
                top,second=neg.sort(dim=-1,descending=True,stable=True).values[...,:2].unbind(-1)
                bad=top+.5*(top-second) if gap else top
                loss=(F.softplus(-pos)+F.softplus(bad)).mean()/2+.1*param.square().mean()
                if step in (0,60):
                    with torch.no_grad():
                        b=torch.cat(bits,dim=2).numpy()
                        if step==0:
                            initial=b
                        m=deploy(gain.detach().numpy())
                        for i,d in enumerate(data[:n]):
                            serial=np.frombuffer(pack(m,d,2),'u1').reshape(-1,64)
                            assert np.array_equal(np.packbits(b[i],axis=1),serial[:,:48])
                            exact=predict(d,m)[idx,col]
                            assert np.max(abs(z[i].numpy()-exact))<1e-4
                        logs.append(dict(arm=arm,step=step,loss=loss.item(),positive=pos.mean().item(),
                            winner=top.mean().item(),runner=second.mean().item(),
                            tail=(neg>=.08585870779414241).sum().item()/(n*480*39),
                            clipped=(param.abs()==.5).sum().item(),flips=(initial!=b).mean(),
                            constant=(b.max((0,1))==b.min((0,1))).sum()))
                if step<60:
                    loss.backward()
                    assert torch.isfinite(param.grad).all()
                    opt.step()
                    with torch.no_grad():
                        param.clamp_(-.5,.5)
            print(logs[-1],flush=True)
            report(arm,m)
    assert len(rows)==220
    save(ROOT/'gain-training.csv',rows)
    save(ROOT/'gain-training-fit.csv',logs)


if __name__=='__main__':
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run()
