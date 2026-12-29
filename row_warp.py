"""From CameraLab after patch_stats and band_grad."""
from patch_stats import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,rotate,ANGLES,fit,pack,cv2,Path,ThreadPoolExecutor,
    HASH,torch,F,Dinov2Model,digest,normalize,compare,load)
from sig_block import SIG,SiglipVisionModel
import time


def image(r):
    path=Path('abo')/r['file']
    assert digest(path)==r['sha256']
    im=cv2.imread(str(path))
    support=(im.min(2)<235).astype('uint8')
    support=cv2.morphologyEx(support,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,marks,stats,_=cv2.connectedComponentsWithStats(support,8)
    select=stats[:,4]>max(8,support.size*.0005)
    select[0]=False
    mask=select[marks].astype('uint8')
    fallback=mask.mean()<.015
    if fallback:
        mask[:]=1
    x,y,w,h=cv2.boundingRect(mask)
    fg=np.where(mask[:,:,None]>0,im,255)[y:y+h,x:x+w]
    a=cv2.resize(fg,(420,420),interpolation=cv2.INTER_AREA)
    m=cv2.resize(mask[y:y+h,x:x+w],(420,420),interpolation=cv2.INTER_NEAREST)
    left=m.argmax(1)
    right=419-m[:,::-1].argmax(1)
    span=np.where(m.any(1),right-left+1,0)
    grid=np.arange(420,dtype='f')
    xx=(left[:,None]+grid[None,:]*(span[:,None]-1)/419).astype('f')
    xx[span<8]=grid
    yy=np.broadcast_to(grid[:,None],xx.shape).copy()
    b=cv2.remap(a,xx,yy,cv2.INTER_LINEAR)
    b[span==0]=255
    assert np.array_equal(a[(span>0)&(span<8)],b[(span>0)&(span<8)])
    pair=np.full((2,448,448,3),255,'u1')
    pair[:,14:434,14:434]=np.stack([a,b])[:,:,:,::-1]
    return pair,[2*w<h,fallback,(span==0).sum(),((span>0)&(span<8)).sum(),((span>=8)&(span<420)).sum()]


@torch.inference_mode()
def extract(records):
    cv2.setNumThreads(1)
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    assert digest(Path('models/siglip2/model.safetensors'))==SIG
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    start=time.perf_counter()
    parts=[]
    with ThreadPoolExecutor(5) as pool:
        for i in range(0,len(records),8):
            rgb,info=map(np.stack,zip(*pool.map(image,records[i:i+8])))
            x=F.avg_pool2d(torch.from_numpy(rgb.reshape(-1,448,448,3)).cuda().permute(0,3,1,2).float()/255,2)
            sig=F.normalize(s((x-.5)/.5).pooler_output)
            low=F.normalize(d((x-mean)/std).last_hidden_state[:,0])
            parts.append((low.cpu().numpy().reshape(-1,2,768),sig.cpu().numpy().reshape(-1,2,768),info))
            if i%512==0:
                print(i,round(time.perf_counter()-start,1),flush=True)
    result=dict(zip(['low','sig','info'],map(np.concatenate,zip(*parts))))
    print('elapsed',time.perf_counter()-start,'support',result['info'].sum(0),flush=True)
    np.savez(ROOT/'row-warp.npz',**result)
    return result


def run(cached=False):
    cv2.setNumThreads(1)
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    records,cats,_=load(True)
    result=read("row-warp") if cached else extract(records)
    fields=np.arange(len(records))
    original={k:np.zeros_like(result[k][:,0]) for k in ('low','sig')}
    def attach(d,f):
        assert len(d['low'])==len(f)
        for k in original:
            original[k][f]=d[k]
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
    support=[]
    info=result['info']
    assert len(records)==len(info)==6024
    for cat in sorted(set(cats)):
        for a in range(0,360,45):
            ix=[i for i,r in enumerate(records) if cats[i]==cat and int(r['degrees'])==a]
            if ix:
                thin,fb,empty,short,stretch=info[ix].sum(0)
                support.append(dict(category=cat,degrees=a,n=len(ix),thin=thin,fallback=fb,
                                    empty=empty,short=short,stretch=stretch))
    rows,strata=[],[]
    control,tails={},{}
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for arm in ('base','square','row','blend'):
        desc={}
        for k,width in [('low',256),('sig',128)]:
            x=original[k]
            if arm in ('square','row'):
                x=result[k][:,int(arm=='row')].copy()
            if arm=='blend':
                x=normalize(x+result[k][:,1])
            assert np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
            desc[k]=x
            model[k+'_mean']=x[train['low'].ravel()].mean(0)
            model[k+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
        def matrix(d):
            idx=d['low'].ravel()
            a=dict(d,low=desc['low'][idx],sig=desc['sig'][idx])
            blob=pack(model,a,2)
            assert len(blob)==16*len(a['low'])
            suffix=np.frombuffer(blob,'u1').reshape(-1,64)[:,48:].copy()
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
            s,mask,c,right,probe=scores(z,0)
            eligible=(s[:,:44].max(2)>=t)&right
            hit=eligible&(c[:,:44]>=h)
            if arm=='base':
                control[key]=hit,right
            flags=info[d['low'].ravel(),0].astype(bool)
            q=flags[1::2][2*probe+np.arange(probe.shape[1])%2]
            enrollment=flags[::2].reshape(-1,2).any(1)[probe[:,:44]]
            err=(s[:,44:].max(2)>=t)&(c[:,44:]>=h)
            for row in evaluate(z,t,h):
                if arm=='base':
                    prior,=[r for r in table('band-grad') if r['arm']==arm and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==float(prior['t']) and h==float(prior['h'])
                n=1 if row['scope']=='first' else len(hit)
                assert hit[:n].sum()==row['correct']
                before=len(strata)
                for thin in [0,1]:
                    use=q[:n]==thin
                    known=use[:,:44]
                    absent=use[:,44:]
                    pairs=mask[:n]&use[:,:,None]
                    strata.append(dict(arm=arm,group=group,category=cat,start=angle,scope=row['scope'],
                        thin=thin,known=known.sum(),correct=(hit[:n]&known).sum(),
                        thin_enrolled=(known&enrollment[:n]).sum(),absent=absent.sum(),
                        unknown=(err[:n]&absent).sum(),pairs=pairs.sum(),false_pairs=(s[:n][pairs]>=t).sum()))
                for field in ['known','correct','absent','unknown','pairs','false_pairs']:
                    assert sum(r[field] for r in strata[before:])==row[field]
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,
                    eligible=eligible[:n].sum(),rank_gain=(right&~control[key][1])[:n].sum(),
                    rank_loss=(~right&control[key][1])[:n].sum(),gained=(hit&~control[key][0])[:n].sum(),
                    lost=(~hit&control[key][0])[:n].sum(),**row))
        print(arm,t,h,flush=True)
    assert len(rows)==176 and len(strata)==352
    save(ROOT/'row-warp.csv',rows)
    save(ROOT/'row-support.csv',support)
    save(ROOT/'row-strata.csv',strata)


if __name__=='__main__':
    with threadpool_limits(1):
        import sys
        run('--cached' in sys.argv)
