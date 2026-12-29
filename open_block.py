"""From CameraLab after azimuth and band_grad."""
from patch_stats import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,rotate,ANGLES,fit,pack,cv2,Path,ThreadPoolExecutor,
    HASH,torch,F,Dinov2Model,digest,normalize,compare,picture,load)
import copy


def adapt(records,train,original,model):
    torch.manual_seed(2026)
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    net=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval().requires_grad_(False)
    block=net.encoder.layer[-1]
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    ids=train['low'].ravel()
    assert len(set(ids))==960
    def embedding(layer,z):
        return F.normalize(net.layernorm(layer(z)[0])[:,0])
    @torch.no_grad()
    def forward(batch):
        rgb=np.stack(list(pool.map(picture,batch)))
        x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
        out=net((x-mean)/std,output_hidden_states=True)
        h=out.hidden_states[-2]
        assert h.shape[1:]==(257,768)
        f=F.normalize(out.last_hidden_state[:,0])
        assert torch.equal(embedding(block,h),f)
        return h,f.cpu().numpy()
    with ThreadPoolExecutor(4) as pool:
        cache=torch.empty((960,257,768),device='cuda')
        before=np.empty_like(original[ids])
        for i in range(0,960,16):
            cache[i:i+16],before[i:i+16]=forward([records[k] for k in ids[i:i+16]])
    cosine=(before*original[ids]).sum(1)
    assert cosine.min()>.9999
    initial=dict(model,low_mean=original[ids].mean(0))
    old=pack(initial,dict(train,low=original[ids]),2)
    new=pack(initial,dict(train,low=before),2)
    assert old==new, np.count_nonzero(np.frombuffer(old,'u1')!=np.frombuffer(new,'u1'))
    print('training replay',cosine.min(),len(old),flush=True)
    projection=torch.from_numpy(model['low_proj']).cuda()
    logs=[]
    layers={}
    for arm,t in [('float',.5),('sign',.4)]:
        layer=copy.deepcopy(block).requires_grad_(True)
        assert not layer.training and not any(p.requires_grad for p in net.parameters())
        optimizer=torch.optim.AdamW(layer.parameters(),lr=3e-5,weight_decay=.01)
        for epoch in range(8):
            with torch.no_grad():
                center=torch.from_numpy(initial['low_mean']).cuda() if not epoch else torch.cat(
                    [embedding(layer,b) for b in cache.split(16)]).mean(0)
            for j,z in enumerate(cache.split(160)):
                optimizer.zero_grad(set_to_none=True)
                v=torch.cat([embedding(layer,b) for b in z.split(16)]).view(40,4,768).transpose(0,1)
                q=F.normalize(v-center,dim=2)
                g=F.normalize((q.roll(1,0)+q.roll(-1,0))/2,dim=2)
                projected=g@projection
                signs=torch.where(projected>=0,1.,-1.)
                approx=projected.tanh()
                proxy=signs+(approx-approx.detach())
                if arm=='sign':
                    q=F.normalize(q@projection,dim=2)
                    g=proxy/16
                score=q@g.transpose(1,2)
                mate=score.diagonal(dim1=1,dim2=2)
                bad=score.masked_fill(torch.eye(40,dtype=torch.bool,device='cuda'),-torch.inf).max(2).values
                loss=(F.softplus((t-mate)/.05)+F.softplus((bad-t)/.05)).mean()/2
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(layer.parameters(),1,error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    info={}
                    for name,values in [('mate',mate),('bad',bad)]:
                        for p in [5,50,95]:
                            info[name+str(p)]=float(torch.quantile(values,p/100))
                    logs.append(dict(arm=arm,epoch=epoch+1,panel=j,loss=float(loss),norm=float(grad),
                        rank=int((mate>bad).sum()),pass_true=int((mate>=t).sum()),pass_bad=int((bad>=t).sum()),
                        n=160,positive=float((signs>0).float().mean()),
                        constant=int((signs.mean((0,1)).abs()==1).sum()),
                        saturated=float(((1-approx.square())<.01).float().mean()),**info))
            print(arm,epoch+1,np.mean([r['loss'] for r in logs[-6:]]),flush=True)
        layers[arm]=layer.requires_grad_(False)
    assert len(logs)==96
    save(ROOT/'open-training.csv',logs)
    result={k:np.empty_like(original) for k in layers}
    with torch.no_grad(),ThreadPoolExecutor(4) as pool:
        for i in range(0,len(records),16):
            z,f=forward(records[i:i+16])
            assert (original[i:i+16]*f).sum(1).min()>.9999
            for k,m in layers.items():
                result[k][i:i+16]=embedding(m,z).cpu().numpy()
            if i%1024==0:
                print('extract',i,flush=True)
    np.savez(ROOT/'open-block.npz',**result)
    return result


def run():
    cv2.setNumThreads(1)
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    records,cats,result=load(True)
    fields=np.arange(len(records))
    original=np.zeros_like(result['cls'])
    def attach(d,f):
        assert len(d['low'])==len(f)
        original[f]=d['low']
        return dict(d,low=f[:,None])
    old=attach(read('opposite'),fields[:2928])
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    cal=[fetch(ix[40:80]) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=attach(read('azimuth'),fields[4476:])
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            d=attach(d,fields[2928+ix])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    rows=[]
    control={}
    tails={}
    updated=read('last-block')
    for arm in ['base','trained','float','sign']:
        if arm=='float':
            updated=adapt(records,train,original,model)
        desc=original if arm=='base' else updated[arm]
        assert np.isfinite(desc).all()
        model['low_mean']=desc[train['low'].ravel()].mean(0)
        def matrix(d):
            a=dict(d,low=desc[d['low'].ravel()])
            blob=pack(model,a,2)
            assert len(blob)==16*len(a['low'])
            suffix=np.frombuffer(blob,'u1').reshape(-1,64)[:,32:].copy()
            assert np.array_equal(tails.setdefault(id(d),suffix),suffix)
            return compare(model,blob,subset(a,slice(1,None,2)))[1]
        x=matrix(train)
        scale=StandardScaler().fit(x.reshape(-1,15))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        blocks=[scores(design(matrix(d))@w,0) for d in cal]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for key,d in test.items():
            group,cat,angle=key
            v=matrix(d)
            z=design(v)@w
            u=normalize(desc[d['low'].ravel()]-model['low_mean'])
            full=u[1::2]@normalize(u[::2].reshape(-1,2,768).mean(1)).T
            real=scores(full,0)[3]
            hashed=scores(v[:,:,0],0)[3]
            s,_,c,right,_=scores(z,0)
            eligible=(s[:,:44].max(2)>=t)&right
            hit=eligible&(c[:,:44]>=h)
            if arm=='base':
                control[key]=hit,right
            for row in evaluate(z,t,h):
                if arm=='base':
                    prior,=[r for r in table('band-grad') if r['arm']==arm and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==float(prior['t']) and h==float(prior['h'])
                n=1 if row['scope']=='first' else len(hit)
                assert hit[:n].sum()==row['correct']
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,
                    float_rank=real[:n].sum(),hash_rank=hashed[:n].sum(),eligible=eligible[:n].sum(),rank_gain=(right&~control[key][1])[:n].sum(),
                    rank_loss=(~right&control[key][1])[:n].sum(),gained=(hit&~control[key][0])[:n].sum(),
                    lost=(~hit&control[key][0])[:n].sum(),**row))
        if arm in ('base','trained'):
            prior=[r for r in table('last-block') if r['arm']==arm]
            new=[r for r in rows if r['arm']==arm]
            assert len(prior)==len(new)==44
            for a,b in zip(prior,new):
                assert all(str(v)==a[k] for k,v in b.items())
        print(arm,t,h,flush=True)
    assert len(rows)==176
    save(ROOT/'open-block.csv',rows)



if __name__=='__main__':
    with threadpool_limits(1):
        run()
