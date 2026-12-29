"""CameraLab after patch_stats."""
from band_grad import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,encoder,rotate,ANGLES,fit,groups,pack,crop,cv2,Path,
    hashlib,ThreadPoolExecutor)
from collections import defaultdict
from record64 import compare


from opposite_extract import HASH,torch,F,Dinov2Model,digest
from record64 import normalize
import time


from patch_stats import picture,load


@torch.inference_mode()
def extract(records,indices):
    assert len(np.unique(indices))==len(indices)==960
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    model=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    parts=defaultdict(list)
    start=time.perf_counter()
    centers={}
    proj=np.random.default_rng(2026).normal(size=(768,32)).astype('f')
    local={6:[],12:[]}
    def select(a,b,shared):
        if shared:
            best=(a@b.T).max(1)
            keep=np.argsort(-best,kind='stable')[:max(4,(len(a)+1)//2)]
            start=keep[0]
        else:
            keep=np.arange(len(a))
            start=(a@a.mean(0)).argmax()
        chosen=[start]
        for _ in range(min(4,len(keep))-1):
            valid=np.setdiff1d(keep,chosen)
            chosen.append(valid[(a[valid]@a[chosen].T).max(1).argmin()])
        return np.resize(chosen,4)
    def batches(items,training):
        with ThreadPoolExecutor(4) as pool:
            for i in range(0,len(items),16):
                rgb=np.stack(list(pool.map(picture,items[i:i+16])))
                x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
                fg=(x.amin(1,keepdim=True)*255<235)
                narrow=2*fg.any(2).sum(2)<fg.any(3).sum(2)
                mask=F.avg_pool2d(fg.float(),14).flatten(2).transpose(1,2)>=.5
                n=mask.sum(1)
                if not training:
                    parts['count'].append(n.cpu().numpy())
                    parts['narrow'].append(narrow.cpu().numpy())
                out=model((x-mean)/std,output_hidden_states=True)
                assert len(out.hidden_states)==13
                if not training:
                    parts['cls'].append(F.normalize(out.last_hidden_state[:,0]).cpu().numpy())
                for j in [6,12]:
                    raw=model.layernorm(out.hidden_states[j])
                    if j==12:
                        assert torch.allclose(raw,out.last_hidden_state)
                    z=F.normalize(raw[:,1:],dim=-1)
                    assert z.shape[1:]==(256,768)
                    tokens=z[mask[:,:,0]]
                    if training:
                        parts[j].append(tokens.double().sum(0).cpu().numpy())
                        parts[-j].append(len(tokens))
                        continue
                    patches=np.split(tokens.cpu().numpy(),n.cpu().numpy().ravel().cumsum()[:-1])
                    patches=[normalize(a-centers[j]) for a in patches]
                    assert min(map(len,patches))>0
                    for r,a in enumerate(patches):
                        b=patches[r^2]
                        q=normalize(a@proj)
                        assert np.allclose(np.linalg.norm(q,axis=1),1)
                        local[j].append((q,*(np.packbits(q[select(a,b,t)]>=0,axis=1)
                                             for t in (False,True))))
                if i%1024==0:
                    print(training,i,flush=True)
    batches([records[k] for k in indices],True)
    for j in local:
        centers[j]=(np.sum(parts[j],axis=0)/sum(parts[-j])).astype('f')
    batches(records,False)
    print('seconds',time.perf_counter()-start,flush=True)
    return {k:np.vstack(parts[k]) for k in ['count','narrow','cls']},local


def match(blob,queries):
    codes=np.frombuffer(blob,'u1').reshape(-1,64)[:,:32].copy()
    ids=codes.view('<u4').reshape(-1,8)
    keep=~np.tril(ids[:,:,None]==ids[:,None,:],-1).any(2)
    count=keep.sum(1)
    signs=(np.unpackbits(codes,axis=1).astype('f')*2-1)/np.sqrt(np.float32(32))
    rows=[]
    for q in queries:
        sim=(q@signs.reshape(-1,32).T).reshape(len(q),len(codes),8)
        sim[:,~keep]=-np.inf
        top=sim.max(0)
        reverse=sim.argmax(0)
        forward=sim.argmax(2)
        mutual=(forward[reverse,np.arange(len(codes))[:,None]]==np.arange(8))&keep
        best=np.sort(top,axis=1)[:,::-1]
        second=np.where(count>1,best[:,1],best[:,0])
        rows.append(np.column_stack([sim.max(2).mean(0),np.where(keep,top,0).sum(1)/count,
                                     (best[:,0]+second)/2,mutual.sum(1)/count]))
    return np.stack(rows),count


def run():
    cv2.setNumThreads(1)
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    records,cats,prior_cache=load(True)
    training_ix=(4*order[:,:40].reshape(-1,1)+np.arange(4)).ravel()
    result,local=extract(records,training_ix)
    assert np.array_equal(result["count"],prior_cache["count"])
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
    cosine=(original*result['cls']).sum(1)
    print('minimum cosine, patches',cosine.min(),result['count'].min(),flush=True)
    assert cosine.min()>.9999
    rows=[]
    support=[]
    control={}
    tails={}
    stats=[]
    assert np.array_equal(training_ix,train['low'].ravel())
    model['low_mean']=original[training_ix].mean(0)
    for arm,j,selection in [('base',0,0),('spread6',6,1),('shared6',6,2),('spread12',12,1),('shared12',12,2)]:
        counts={}
        def matrix(d):
            ids=d['low'].ravel()
            a=dict(d,low=original[ids])
            blob=pack(model,a,2)
            rec=np.frombuffer(blob,'u1').reshape(-1,64).copy()
            assert len(blob)==16*len(ids)
            if j:
                assert np.array_equal(ids[::4]^2,ids[2::4])
                rec[:,:32]=np.stack([local[j][i][selection] for i in ids[::2]]).reshape(-1,32)
                blob=rec.tobytes()
            assert np.array_equal(tails.setdefault(id(d),rec[:,32:]),rec[:,32:])
            x=compare(model,blob,subset(a,slice(1,None,2)))[1]
            if not j:
                return x
            v,counts[id(d)]=match(blob,[local[j][i][0] for i in ids[1::2]])
            return np.dstack([v,x[:,:,1:]])
        x=matrix(train)
        scale=StandardScaler().fit(x.reshape(-1,x.shape[2]))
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
            z=design(matrix(d))@w
            s,mask,c,right,probe=scores(z,0)
            eligible=(s[:,:44].max(2)>=t)&right
            hit=eligible&(c[:,:44]>=h)
            ids=d['low'].ravel()
            size=result['count'].ravel()[ids[1::2]]
            q=2*probe+np.arange(len(size))%2
            for lo,hi in [(0,32),(32,96),(96,257)]:
                take=(size[q]>=lo)&(size[q]<hi)
                absent=take[:,44:]
                err=(s[:,44:].max(2)>=t)&(c[:,44:]>=h)
                valid=mask&take[:,:,None]
                stats.append(dict(arm=arm,group=group,category=cat,start=angle,lower=lo,
                     known=take[:,:44].sum(),correct=(hit&take[:,:44]).sum(),absent=absent.sum(),
                     unknown=(absent&err).sum(),pairs=valid.sum(),false_pairs=((s>=t)&valid).sum()))
            if j:
                for thin in (0,1):
                    use=result['narrow'].ravel()[ids[::2]]==thin
                    support.append(dict(arm=arm,group=group,category=cat,start=angle,thin=thin,
                        faces=use.sum(),short=((result['count'].ravel()[ids[::2]]<4)&use).sum(),
                        records_with_repeat=((counts[id(d)]<8)&use.reshape(-1,2).any(1)).sum()))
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
                    eligible=eligible[:n].sum(),rank_gain=(right&~control[key][1])[:n].sum(),
                    rank_loss=(~right&control[key][1])[:n].sum(),gained=(hit&~control[key][0])[:n].sum(),
                    lost=(~hit&control[key][0])[:n].sum(),**row))
        print(arm,t,h,flush=True)
    assert len(rows)==220
    save(ROOT/'part-codes-size.csv',stats)
    save(ROOT/'part-codes.csv',rows)
    save(ROOT/'part-codes-support.csv',support)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
