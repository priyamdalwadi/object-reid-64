"""From CameraLab after azimuth and band_grad."""
from patch_stats import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,rotate,ANGLES,fit,pack,cv2,Path,ThreadPoolExecutor,
    HASH,torch,F,Dinov2Model,digest,normalize,compare,picture,load)

def margin(z):
    i=np.arange(480)
    same=i[:,None]//80==np.arange(240)//40
    wrong=same&(i[:,None]//2!=np.arange(240))
    assert (wrong.sum(1)==39).all()
    return z[i,i//2]-z[wrong].reshape(480,39).max(1)


from opposite_extract import SiglipVisionModel
import copy

SIG='612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b'


def adapt(records,train,original,model):
    torch.manual_seed(2026)
    folder=Path('models/siglip2')
    assert digest(folder/'model.safetensors')==SIG
    net=SiglipVisionModel.from_pretrained(folder,local_files_only=True).cuda().eval().requires_grad_(False)
    vision=net.vision_model
    block=vision.encoder.layers[-1]
    ids=train['sig'].ravel()
    assert len(set(ids))==960
    def last(layer,z):
        return vision.post_layernorm(layer(z,attention_mask=None)[0])
    @torch.no_grad()
    def forward(batch):
        rgb=np.stack(list(pool.map(picture,batch)))
        x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
        out=net((x-.5)/.5,output_hidden_states=True)
        h=out.hidden_states[-2]
        assert h.shape[1:]==(196,768)
        a=last(block,h)
        assert torch.equal(a,out.last_hidden_state)
        assert torch.equal(vision.head(a),out.pooler_output)
        return h,a,F.normalize(out.pooler_output).cpu().numpy()
    with ThreadPoolExecutor(4) as pool:
        hidden=torch.empty((960,196,768),device='cuda')
        tokens=torch.empty_like(hidden)
        before=np.empty_like(original[ids])
        for i in range(0,960,16):
            hidden[i:i+16],tokens[i:i+16],before[i:i+16]=forward([records[k] for k in ids[i:i+16]])
    cosine=(before*original[ids]).sum(1)
    assert cosine.min()>.9999
    old=pack(model,dict(train,sig=original[ids]),2)
    new=pack(model,dict(train,sig=before),2)
    assert old==new
    print('training replay',cosine.min(),len(old),flush=True)
    layers={}
    logs=[]
    for arm,src,cache in [('pool',vision.head,tokens),('block',block,hidden)]:
        torch.manual_seed(2026)
        def embedding(layer,z):
            return F.normalize(layer(z) if arm=='pool' else vision.head(last(layer,z)))
        layer=copy.deepcopy(src).requires_grad_(True)
        assert not layer.training and not any(p.requires_grad for p in net.parameters())
        size=sum(p.numel() for p in layer.parameters())
        optimizer=torch.optim.AdamW(layer.parameters(),lr=3e-5,weight_decay=.01)
        labels=torch.arange(40,device='cuda').repeat(4)
        for epoch in range(8):
            for j,z in enumerate(cache.split(160)):
                optimizer.zero_grad(set_to_none=True)
                v=torch.cat([embedding(layer,b) for b in z.split(16)]).view(40,4,768).transpose(0,1)
                logits=v@v.roll(-1,0).transpose(1,2)/.07
                a,b=[k.reshape(160,40) for k in (logits,logits.transpose(1,2))]
                loss=(F.cross_entropy(a,labels)+F.cross_entropy(b,labels))/2
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(layer.parameters(),1,error_if_nonfinite=True)
                assert grad>0 and all(p.grad is None for p in net.parameters())
                optimizer.step()
                correct=sum(int((x.argmax(1)==labels).sum()) for x in (a,b))
                logs.append(dict(arm=arm,epoch=epoch+1,panel=j,loss=float(loss.detach()),correct=correct,n=320,
                                 norm=float(grad),parameters=size))
            print(arm,epoch+1,np.mean([r['loss'] for r in logs[-6:]]),flush=True)
        layers[arm]=layer.requires_grad_(False)
    assert len(logs)==96
    save(ROOT/'sig-training.csv',logs)
    result={k:np.empty_like(original) for k in layers}
    with torch.no_grad(),ThreadPoolExecutor(4) as pool:
        for i in range(0,len(records),16):
            h,a,f=forward(records[i:i+16])
            assert (original[i:i+16]*f).sum(1).min()>.9999
            for arm,z in [('pool',a),('block',h)]:
                result[arm][i:i+16]=embedding(layers[arm],z).cpu().numpy()
            if i%1024==0:
                print('extract',i,flush=True)
    np.savez(ROOT/'sig-block.npz',**result)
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
        original[f]=d['sig']
        return dict(d,sig=f[:,None])
    old=attach(read('opposite'),fields[:2928])
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    cal=[fetch(ix[40:80]) for ix in order]
    pools={'same':train,'separate':fetch(order[:,80:120])}
    sets=[set(fam[:,i:i+40].ravel()) for i in [0,40,80]]
    assert sum(map(len,sets))==len(set.union(*sets))
    assert sum(map(len,clean.values()))==387
    print('role family counts',list(map(len,sets)),flush=True)
    test={}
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
    rows,logs,margins=[],[],[]
    control={}
    tails={}
    prior=table('separate-head')
    for arm in ['base','pool','block']:
        if arm=='pool':
            updated=adapt(records,train,original,model)
        desc=original if arm=='base' else updated[arm]
        assert np.isfinite(desc).all()
        model['sig_mean']=desc[train['sig'].ravel()].mean(0)
        def matrix(d):
            a=dict(d,sig=desc[d['sig'].ravel()])
            blob=pack(model,a,2)
            assert len(blob)==16*len(a['low'])
            suffix=np.frombuffer(blob,'u1').reshape(-1,64)[:,np.r_[0:32,48:64]].copy()
            assert np.array_equal(tails.setdefault(id(d),suffix),suffix)
            return compare(model,blob,subset(a,slice(1,None,2)))[1]
        bits=np.unpackbits(np.frombuffer(pack(model,dict(train,sig=desc[train['sig'].ravel()]),2),
                          'u1').reshape(-1,64)[:,32:48],axis=1)
        features={name:matrix(d) for name,d in pools.items()}
        calibration=[matrix(d) for d in cal]
        panels={key:matrix(d) for key,d in test.items()}
        for role,x in features.items():
            scale=StandardScaler().fit(x.reshape(-1,15))
            def design(v):
                return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
            w,diag=fit(design(x),'smooth',None)
            raw=np.r_[w[:-1]/scale.scale_,w[-1]-scale.mean_@(w[:-1]/scale.scale_)]
            blocks=[scores(design(v)@w,0) for v in calibration]
            p=np.concatenate([s[m] for s,m,*_ in blocks])
            t=np.nextafter(np.sort(p)[-824],np.inf)
            h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
            assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
            logs.append(dict(arm=arm,role=role,t=t,h=h,positive=bits.mean(),constant=(np.ptp(bits,axis=0)==0).sum(),**diag,
                **{'w'+str(i):val for i,val in enumerate(w)},
                **{'raw'+str(i):val for i,val in enumerate(raw)}))
            for name,v in features.items():
                z=design(v)@w
                assert np.allclose(z,v@raw[:-1]+raw[-1])
                for cue,vv in [('SigLIP',v[:,:,1]),('all',z)]:
                    gap=margin(vv)
                    margins.append(dict(arm=arm,role=role,pool=name,cue=cue,rank=(gap>0).sum(),
                        n=len(gap),mean=gap.mean(),p05=np.quantile(gap,.05),median=np.median(gap)))
            for key,v in panels.items():
                group,cat,angle=key
                z=design(v)@w
                s,_,c,right,_=scores(z,0)
                eligible=(s[:,:44].max(2)>=t)&right
                hit=eligible&(c[:,:44]>=h)
                err=(s[:,44:].max(2)>=t)&(c[:,44:]>=h)
                if arm=='base':
                    control[key,role]=hit,err
                prev,bad=control[key,role]
                for row in evaluate(z,t,h):
                    if arm=='base':
                        ref,=[r for r in prior if r['arm']==arm and r['role']==role and r['category']==cat and
                             r['start']==str(angle) and r['scope']==row['scope']]
                        assert all(str(val)==ref[k] for k,val in row.items())
                        assert int(ref['eligible'])==eligible[:1 if row['scope']=='first' else len(hit)].sum()
                    n=1 if row['scope']=='first' else len(hit)
                    assert hit[:n].sum()==row['correct'] and err[:n].sum()==row['unknown']
                    rows.append(dict(arm=arm,role=role,category=cat,start=angle,
                        eligible=eligible[:n].sum(),gained=(hit&~prev)[:n].sum(),lost=(~hit&prev)[:n].sum(),
                        added=(err&~bad)[:n].sum(),removed=(~err&bad)[:n].sum(),**row))
    assert len(rows)==192 and len(logs)==6 and len(margins)==24
    for name,data in [('sig-block',rows),('sig-fit',logs),('sig-margin',margins)]:
        save(ROOT/(name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
