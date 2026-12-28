"""One frozen transfer benchmark. pack and score are separate processes."""
import csv
from pathlib import Path
import json
import sys
import numpy as np
from quarter_final import ROOT,BASE,report,digest,compare,encode,save

SAMPLE=BASE/'transfer-sample.csv'
LOCK=BASE/'transfer-lock.csv'
CATS=['TABLE','SOFA','LAMP']


def prepare():
    import os
    os.environ['USE_TF']='0'
    import torch,cv2
    from quarter_extract import HASH,crop,Dinov2Model,SiglipVisionModel,F
    cv2.setNumThreads(1)
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    d=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    s=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    assert digest(SAMPLE)==digest(Path('abo')/SAMPLE.name)
    records=list(csv.DictReader(SAMPLE.open()))
    assert len({r['sha256'] for r in records})==len(records)
    assert len({r['spin'] for r in records})*3==len(records)
    hashes={p.name:digest(p) for p in [SAMPLE,LOCK,BASE/'quarter-lock.csv']}
    for cat in CATS:
        subset=[r for r in records if r['category']==cat]
        assert len(subset)>66
        known,queries,unknown=[],[],[]
        for i in range(0,len(subset),3):
            group=subset[i:i+3]
            assert [int(r['degrees']) for r in group]==[0,90,270]
            assert len(set(r['spin'] for r in group))==1
            assert all(r['role']==('known' if i<66 else 'absent') for r in group)
            assert all(int(r['direction'])==[90,270][i//3%2] for r in group)
            if i<66:
                known.append(group[0])
                queries.extend(group[1:])
            else:
                unknown.append(group[1+i//3%2])
        images,lab,failed=[],[],0
        for rec in known+queries+unknown:
            path=Path('abo')/rec['file']
            assert digest(path)==rec['sha256']
            rgb,_,bands,fail=crop(cv2.imread(str(path)))
            images.append(rgb)
            lab.append(bands)
            failed+=int(fail)
        print(cat,'used',len(images),'fallback',failed,flush=True)
        parts=[]
        with torch.inference_mode():
            for i in range(0,len(images),8):
                x=torch.from_numpy(np.stack(images[i:i+8])).cuda().permute(0,3,1,2).float()/255
                x=F.avg_pool2d(x,2)
                sig=F.normalize(s((x-.5)/.5).pooler_output)
                low=F.normalize(d((x-mean)/std).last_hidden_state[:,0])
                parts.append((low.cpu().numpy(),sig.cpu().numpy()))
        a,b=map(np.vstack,zip(*parts))
        data=dict(low=a,sig=b,lab=np.stack(lab))
        q=ROOT/f'{cat}-q.npz'
        np.savez(q,**{k:v[22:] for k,v in data.items()})
        hashes[q.name]=digest(q)
        for r in csv.DictReader((BASE/'quarter-lock.csv').open()):
            path=ROOT/(r['method']+'.npz')
            assert digest(path)==r['sha']
            with np.load(path) as model:
                blob=encode(model,{k:v[:22] for k,v in data.items()})
            assert len(blob)==1408
            gallery=ROOT/f"{cat}-{r['method']}.bin"
            gallery.write_bytes(blob)
            hashes[gallery.name]=digest(gallery)
    (ROOT/'transfer-hashes.json').write_text(json.dumps(hashes,sort_keys=True,indent=2))


def score():
    hashes=json.loads((ROOT/'transfer-hashes.json').read_text())
    for name,h in hashes.items():
        assert digest((BASE if name.endswith('.csv') else ROOT)/name)==h
    models={r['method']:r['sha'] for r in csv.DictReader((BASE/'quarter-lock.csv').open())}
    rows=[]
    for rule in csv.DictReader(LOCK.open()):
        name=rule['model']
        path=ROOT/(name+'.npz')
        assert digest(path)==models[name]
        mats=[]
        with np.load(path) as model:
            for cat in CATS:
                with np.load(ROOT/f'{cat}-q.npz') as q:
                    blob=(ROOT/f'{cat}-{name}.bin').read_bytes()
                    assert len(blob)==1408
                    scores=compare(model,blob,q)[0]
                    mats.append((scores[:44],scores[44:]))
        for cat,panel in zip(CATS+['pooled'],[[m] for m in mats]+[mats]):
            cut,gap=float(rule['cutoff']),float(rule['gap'])
            r=report(panel,cut,gap)
            # Check counts directly from thresholded scalar scores.
            k,u=map(np.vstack,zip(*panel))
            z=np.vstack([k,u])
            ties=(z==z.max(1,keepdims=True)).sum(1)>1
            assert gap==0
            win=z.argmax(1)
            valid=(z.max(1)>=cut)&~ties
            truth=np.arange(len(k))//2%22
            assert r['correct']==sum(valid[:len(k)]&(win[:len(k)]==truth))
            assert r['unknown']==sum(valid[len(k):])
            assert r['false_pairs']==(z>=cut).sum()-(k[np.arange(len(k)),truth]>=cut).sum()
            rows.append(dict(arm=rule['arm'],category=cat,ties=int(ties.sum()),**r))
        print(rule['arm'],r)
    save(ROOT/'transfer-results.csv',rows)


if __name__=='__main__':
    {'prepare':prepare,'score':score}[sys.argv[1]]()
