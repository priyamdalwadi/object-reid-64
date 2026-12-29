"""Run from CameraLab with earlier ABO and NiVe1303 archives."""
from blend_transfer import run,np,ROOT,save,subset,threadpool_limits
from opposite_extract import torch,cv2,Path,Dinov2Model,SiglipVisionModel,HASH,digest,F
from quarter_extract import crop
from vehicle_nive import select,ZIP,zipfile,hashlib
from look_data import groups,audit_source
from fixed_transfer import table,BASE
import csv


def source_bytes():
    def rows(name):
        with (BASE/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    chairs=[r for r in rows('abo-chairs') if int(r['degrees'])%90==0]
    shoes=rows('abo-sneakers')
    for panel,key,angle,views,n in [(chairs,'spin','degrees',[0,90,180,270],22),
                                     (shoes,'main_image','photo_index',list(range(5)),60)]:
        names=[r[key] for r in panel[::len(views)]]
        assert len(set(names))==len(names)==n
        assert [(r[key],int(r[angle])) for r in panel]==[(k,j) for k in names for j in views]
    original=set(sum(groups(),[]))
    extra=table('final-eligible')
    used=original|{r['spin'] for r in extra}
    chair_ids={r['spin'] for r in chairs}
    ids=sorted(used|chair_ids)
    family=dict(zip(ids,audit_source(ids,extra+chairs)))
    print('chair overlap spin, family',len(used&chair_ids),
          len({family[k] for k in used}&{family[k] for k in chair_ids}),flush=True)
    archive=Path('vehicles/nive-verified.zip')
    assert digest(archive)==ZIP
    with zipfile.ZipFile(archive) as z:
        _,items=select(z,True,False,300)
        ids=[k.split('/')[-2] for k in items]
        assert ids[:300]==ids[300:600] and len(set(ids))==600
        images=[z.read(k) for k in items]
    assert len(set(hashlib.sha256(b).digest() for b in images))==900
    product=[]
    for row in chairs+shoes:
        raw=(Path('abo')/row['file']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==row['sha256']
        product.append(raw)
    raw=product+images
    assert len(raw)==1288
    return raw


@torch.inference_mode()
def inputs():
    raw=source_bytes()
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    out=[]
    for start in range(0,len(raw),16):
        frames=[cv2.imdecode(np.frombuffer(b,np.uint8),1) for b in raw[start:start+16]]
        rgb,_,lab,fb=map(np.stack,zip(*(crop(im) for im in frames)))
        wh=np.array([crop(im,regions=2)[2].shape[::-1] for im in frames])
        x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
        low=F.normalize(d((x-mean)/std).last_hidden_state[:,0])
        sig=F.normalize(s((x-.5)/.5).pooler_output)
        out.append((low.cpu().numpy(),sig.cpu().numpy(),np.column_stack([lab,wh]),fb))
    data={k:np.concatenate(v) for k,v in zip(['low','sig','lab','fallback'],zip(*out))}
    print('fallback',[v.sum() for v in np.split(data['fallback'],[88,388])],flush=True)
    return data


def evaluate(fold,sample,infer,t,h):
    def panel(ix,kind,valid,starts):
        entry=sample(subset(data,ix.ravel()),blind=True)
        s,m,c,right,probe=infer(entry)
        assert np.isfinite(c).all() and len(entry[2]['blob'])==64*len(ix)
        assert np.all(np.diff(np.sort(s,axis=2)[:,:,-2:],axis=2)>0)
        for label,n in starts:
            ok=(s[:n].max(2)>=t)&(c[:n]>=h)
            winner=s[:n].argmax(2)
            columns=np.broadcast_to(np.arange(ok.shape[1]),ok.shape)
            known=valid(columns)&(columns<44)
            unknown=valid(columns)&~known
            if kind=='vehicle':
                unknown=known&(columns%2==1)
                known=known&~unknown
            correct=known&(winner==columns//2)
            nonmate=unknown[:,:,None]|(known[:,:,None]&(columns[:,:,None]//2!=np.arange(22)))
            assert nonmate.sum()==21*known.sum()+22*unknown.sum()
            assert np.array_equal(correct[:,:44],right[:n]&known[:,:44])
            logs.append(dict(fold=fold,domain=kind,scope=label,known=known.sum(),absent=unknown.sum(),
                rank=correct.sum(),eligible=(correct&(s[:n].max(2)>=t)).sum(),correct=(correct&ok).sum(),
                wrong=(known&~correct&ok).sum(),unknown=(unknown&ok).sum(),pairs=nonmate.sum(),
                false_pairs=((s[:n]>=t)&nonmate).sum()))
    panel(np.arange(88).reshape(22,4),'chair',lambda c:c>=0,[('first',1)])
    for j in [1,4]:
        panel(88+5*np.arange(60)[:,None]+[0,j,2,3],'sneaker',
              lambda c:(c%2==0)|(j==1),[('first',1),('rolling',60)])
    for start in range(0,300,22):
        i=(start+np.arange(22))%300
        panel(388+i[:,None]+[0,300,0,600],'vehicle',lambda c:c//2+start<300,[('blocks',1)])
    for domain,scope,k,u in [('chair','first',44,0),('sneaker','first',66,114),
                             ('sneaker','rolling',3960,6840),('vehicle','blocks',300,300)]:
        selected=[r for r in logs if r['domain']==domain and r['scope']==scope and r['fold']==fold]
        assert sum(r['known'] for r in selected)==k and sum(r['absent'] for r in selected)==u


if __name__=='__main__':
    cv2.setNumThreads(1)
    logs=[]
    with threadpool_limits(1):
        data=inputs()
        run(evaluate)
    save(ROOT/'blend-domains.csv',logs)
