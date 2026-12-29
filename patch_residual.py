"""High-resolution DINOv2 and VLAD. Run from CameraLab."""
import time
from sklearn.cluster import KMeans
from surface import (experiment,split,coverage,read,datasets,np,save,ROOT,threadpool_limits,
                     groups,table,encoder,Path,cv2)
from tokens_extract import torch,F,HASH,Dinov2Model,digest,image
from look_data import pack


@torch.inference_mode()
def extract(records,train):
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def batches(ix):
        for i in range(0,len(ix),8):
            x=torch.from_numpy(np.stack([image(records[j]) for j in ix[i:i+8]])).cuda().permute(0,3,1,2)
            occupancy=F.avg_pool2d((x.amin(1,keepdim=True)<235).float(),14).flatten(1)
            mask=occupancy>=.5
            missing=~mask.any(1)
            mask[missing,occupancy[missing].argmax(1)]=True
            hidden=F.normalize(d((x.float()/255-mean)/std).last_hidden_state,dim=2)
            assert hidden.shape[1:]==(1025,768)
            yield hidden[:,0],hidden[:,1:],mask,missing
    rng=np.random.default_rng(2026)
    sample=[]
    start=time.perf_counter()
    for _,z,mask,_ in batches(train):
        for v,use in zip(z,mask.cpu().numpy()):
            ids=np.flatnonzero(use)
            sample.append(v[rng.choice(ids,min(16,len(ids)),replace=False)])
    a=torch.cat(sample).cpu().numpy()
    assert len(sample)==960 and len(a)<=15360
    km=KMeans(n_clusters=8,n_init=3,random_state=2026).fit(a)
    centers=torch.from_numpy(km.cluster_centers_).cuda()
    print('training patches, centers, seconds',len(a),np.bincount(km.labels_),time.perf_counter()-start,flush=True)
    results=[]
    logs=[]
    start=time.perf_counter()
    for i,(cls,z,mask,missing) in enumerate(batches(range(len(records)))):
        dist=centers.square().sum(1)-2*(z@centers.T)
        chosen=dist.argmin(2)
        weights=(chosen[:,:,None]==torch.arange(8,device='cuda')).float()*mask[:,:,None]
        counts=weights.sum(1)
        residual=weights.transpose(1,2)@z-counts[:,:,None]*centers
        vlad=F.normalize(F.normalize(residual,dim=2).flatten(1))
        avg=F.normalize((z*mask[:,:,None]).sum(1))
        results.append(torch.cat([cls,avg,vlad],dim=1).cpu().numpy())
        logs.append(torch.cat([mask.sum(1,keepdim=True),missing[:,None],counts],1).cpu().numpy())
        if i%100==0:
            print(i*8,'of',len(records),flush=True)
    elapsed=time.perf_counter()-start
    v=np.vstack(results)
    stats=np.vstack(logs)
    assert np.array_equal(stats[:,0],stats[:,2:].sum(1))
    print('seconds, min patches, fallback, empty blocks',elapsed,stats[:,0].min(),
          stats[:,1].sum(),(stats[:,2:]==0).sum(),flush=True)
    cls,avg,vlad=np.split(v,[768,1536],axis=1)
    for block in (cls,avg,vlad):
        assert np.allclose(np.linalg.norm(block,axis=1),1,atol=1e-5)
    np.savez(ROOT/'patch-residual.npz',features=v,stats=stats,centers=km.cluster_centers_,
             hashes=np.array([r['sha256'] for r in records]))
    return cls,avg,vlad


def main():
    order,fam,digest_id=split()
    assert digest_id=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    index={(r['spin'],int(r['degrees'])):r for name in
           ['quarter-known','quarter-absent','transfer-sample','opposite'] for r in table(name)}
    records=[index[k,j] for g in groups() for k in g for j in (0,90,180,270)]
    panels=[('original',old,old['lab'][:,None])]
    for i,cat,_,data,_ in datasets():
        if i>=6:
            items=[r for r in table('final-eligible') if r['category']==cat and r['role']!='ref']
            assert len(items)==len(data['lab'])==4*len(clean[cat])
            records.extend(items)
            panels.append((cat,data,data['lab'][:,None]))
    assert len(records)==4476
    rows=experiment(order,panels,0,'base')
    fit=(4*order[:,:40].reshape(-1,1)+np.arange(4)).ravel()
    cls,avg,vlad=extract(records,fit)
    for arm,v in [('global',cls),('mean',avg),('vlad',vlad),
                  ('fusion',np.hstack([cls,vlad])/np.float32(np.sqrt(2)))]:
        modified=[]
        cursor=0
        for cat,data,lab in panels:
            end=cursor+len(data['lab'])
            modified.append((cat,dict(data,low=v[cursor:end]),lab))
            cursor=end
        assert cursor==len(v)
        def build(train):
            predict=encoder(train)
            def layout(x):
                m={}
                for key,width in [('low',256),('sig',128)]:
                    m[key+'_mean']=x[key].mean(0)
                    m[key+'_proj']=np.random.default_rng(2026).normal(size=(x[key].shape[1],width)).astype('f')
                return m
            current=layout(train)
            original=layout({k:d[fit] for k,d in old.items()})
            def inputs(d):
                def tail(model,source):
                    return np.frombuffer(pack(model,source,2),'u1').reshape(-1,64)[:,32:]
                dummy=dict(d,low=np.zeros((len(d['lab']),768),'f'))
                assert np.array_equal(tail(current,d),tail(original,dummy))
                return predict(d)
            return inputs
        rows.extend(experiment(order,modified,0,arm,build))
    save(ROOT/'patch-residual.csv',rows)


if __name__=='__main__':
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        main()
