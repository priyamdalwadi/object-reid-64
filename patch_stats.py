"""Run from CameraLab after azimuth."""
from band_grad import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,encoder,rotate,ANGLES,fit,groups,pack,crop,cv2,Path,
    hashlib,ThreadPoolExecutor)
from collections import defaultdict
from record64 import compare


from opposite_extract import HASH,torch,F,Dinov2Model,digest
from record64 import normalize
import time


def picture(r):
    p=Path('abo')/r['file']
    assert digest(p)==r['sha256']
    return crop(cv2.imread(str(p)))[0]


@torch.inference_mode()
def load(cached):
    index={(r['spin'],int(r['degrees'])):r for name in
           ['quarter-known','quarter-absent','transfer-sample','opposite'] for r in table(name)}
    records=[index[k,j] for g in groups() for k in g for j in (0,90,180,270)]
    cats=np.repeat(['chair0','chair1','chair2','table','sofa','lamp'],488).tolist()
    records.extend(r for r in table('final-eligible') if r['role']!='ref')
    for r in table('azimuth-images'):
        deg=int(r['degrees'])
        if deg%90==45:
            records.append(dict(r,file="reserve/%s_%02d.jpg"%(r['spin'],deg//5)))
    assert len(records)==6024
    cats.extend(r['category'] for r in records[2928:])
    if cached:
        return records,cats,read('patch-stats')
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    model=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    parts=defaultdict(list)
    start=time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(records),16):
            rgb=np.stack(list(pool.map(picture,records[i:i+16])))
            x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
            fg=(x.amin(1,keepdim=True)*255<235)
            narrow=2*fg.any(2).sum(2)<fg.any(3).sum(2)
            mask=F.avg_pool2d(fg.float(),14).flatten(2).transpose(1,2)>=.5
            n=mask.sum(1)
            parts['count'].append(n.cpu().numpy())
            parts['narrow'].append(narrow.cpu().numpy())
            out=model((x-mean)/std,output_hidden_states=True)
            assert len(out.hidden_states)==13
            parts['cls'].append(F.normalize(out.last_hidden_state[:,0]).cpu().numpy())
            for j in [6,12]:
                raw=model.layernorm(out.hidden_states[j])
                if j==12:
                    assert torch.allclose(raw,out.last_hidden_state)
                z=F.normalize(raw[:,1:],dim=-1)
                assert z.shape[1:]==(256,768)
                avg=(z*mask).sum(1)/n.clamp_min(1)
                sd=(((z-avg[:,None])**2*mask).sum(1)/n.clamp_min(1)).sqrt()
                parts['mean'+str(j)].append(avg.cpu().numpy())
                parts['sd'+str(j)].append(sd.cpu().numpy())
            if i%1024==0:
                print(i,flush=True)
    result={k:np.vstack(v) for k,v in parts.items()}
    print('extraction seconds',time.perf_counter()-start,flush=True)
    np.savez(ROOT/'patch-stats.npz',**result)
    return records,cats,result
def run(cached=False):
    cv2.setNumThreads(1)
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    records,cats,result=load(cached)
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
    arms=['base','mean6','sd6','mean12','sd12']
    for arm in arms+[a+'_mix' for a in arms[1:]]:
        desc=original.copy()
        if arm!='base':
            v=result[arm.split('_')[0]]
            invalid=(result['count'].ravel()<2)|(np.linalg.norm(v,axis=1)<1e-8)
            desc=normalize(v)
            if arm.endswith('_mix'):
                desc=desc+original
                invalid|=np.linalg.norm(desc,axis=1)<1e-8
                desc=normalize(desc)
            desc[invalid]=original[invalid]
            counts=defaultdict(lambda:np.zeros(2,int))
            for i,r in enumerate(records):
                counts[cats[i],int(r['degrees']),int(result['narrow'][i,0])]+=[1,int(invalid[i])]
            for (cat,deg,narrow),(n,fallback) in counts.items():
                support.append(dict(arm=arm,category=cat,degrees=deg,narrow=narrow,n=n,fallback=fallback))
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
            z=design(matrix(d))@w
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
                    eligible=eligible[:n].sum(),rank_gain=(right&~control[key][1])[:n].sum(),
                    rank_loss=(~right&control[key][1])[:n].sum(),gained=(hit&~control[key][0])[:n].sum(),
                    lost=(~hit&control[key][0])[:n].sum(),**row))
        print(arm,t,h,flush=True)
    assert len(rows)==396
    save(ROOT/'patch-stats.csv',rows)
    save(ROOT/'patch-support.csv',support)


if __name__=='__main__':
    with threadpool_limits(1):
        import sys
        run('--cached' in sys.argv)


