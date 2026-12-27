"""Independent packed replay from cached encoder outputs. Run in rewind-lab."""
from itertools import combinations
from zipfile import ZipFile
from pathlib import Path
import csv, json, hashlib
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from skimage.feature import local_binary_pattern

def appearance(im):
    rows,cols=np.where(im>10)
    use=rows<=rows.min()+.25*np.ptp(rows)
    pts=rows[use],cols[use]
    texture=local_binary_pattern(im,6,1,'uniform')
    return [np.bincount(z,minlength=8)/use.sum()
            for z in (im[pts]//32,texture[pts].astype(int))]

def encode(dino,sig,seed=2026):
    queries,packed=[],[]
    for x,bits,w in [(dino,256,2/3),(sig,128,1/3)]:
        mat=np.random.default_rng(seed).normal(size=(x.shape[-1],bits))
        q,r=np.linalg.qr(mat)
        z=x@(q*np.sign(np.diag(r))).astype('f')
        queries.append(w*z/np.linalg.norm(z,ord=1,axis=-1,keepdims=True))
        total=sum(np.roll(z,-k,axis=1) for k in [0,4,10,14])
        packed.append(np.packbits(total>=0,axis=-1))
    return np.concatenate(queries,-1),np.concatenate(packed,-1)

def decode(b):
    return np.unpackbits(b,axis=-1).astype('f')*2-1

def build():
    ext=np.load('features/ext.npz')
    ids=list(map(int,next(l for l in Path('review-12.md').read_text(encoding='utf8').splitlines() if l.startswith('    2 3')).split()))
    assert ids==ext['ids'].tolist() and len(set(ids))==68
    tr=np.arange(68)%5!=0
    u,v=encode(ext['features'][tr],np.load('features/siglip_external.npy'))
    bank=[np.ascontiguousarray(z[:,::6]) for z in (u,v)]
    assert sum(z.nbytes for z in bank)==1026432
    q,g=encode(np.vstack([ext['features'][~tr],np.load('coil-cls.npy')]),np.load('features/siglip2.npy'))
    with ZipFile('coil.zip') as f:
        test=np.array([[cv2.imdecode(np.frombuffer(f.read(f'coil-20-proc/obj{i}__{j}.png'),np.uint8),0)
                        for j in range(72)] for i in range(1,21)])
    h=np.array([[appearance(im) for im in obj] for obj in np.vstack([ext['images'][~tr],test])])
    aux=np.rint(sum(np.roll(h,-k,axis=1) for k in (0,4,10,14))*(255/4)).astype('uint8')
    payload=np.concatenate([g,aux.reshape(34,72,16)],axis=-1).tobytes()
    records=np.frombuffer(payload,np.uint8).reshape(34,72,64)
    assert records[0,0].nbytes==64
    return records,q,h,bank

def evaluate(records,q,h,bank):
    g=decode(records[:,:,:48])
    z=records[:,:,48:].reshape(len(g),72,2,8)
    z=np.sqrt(z/z.sum(-1,keepdims=True))
    u,v=bank
    def neighbors(a,b):
        return (a@b.reshape(648,384).T).reshape(len(g),72,54,12).max(-1)
    refs=neighbors(q,decode(v))
    other=neighbors(g,u)
    for angle in [0,10,20,30,40,50,60,70,90,160,-5,5]:
        out=[]
        for j in range(72):
            i=(j+angle//5)%72
            if angle==160:
                assert (i-(j+14))%72==18
            penalty=np.minimum(refs[:,i,None],other[None,:,j]).max(-1)
            score=.75*(q[:,i]@g[:,j].T)-.3*penalty
            for k in range(2):
                dist=np.sqrt(np.maximum(0,1-np.sqrt(h[:,i,k])@z[:,j,k].T))
                score=score+.125*(1-dist).astype('f')
            out.append(score)
        yield angle,np.array(out,dtype='d')

def run():
    records,q,h,bank=build()
    cal=dict(evaluate(records[:14],q[:14],h[:14],bank))
    absent=[]
    for angle in range(0,71,10):
        for a,b in combinations(range(14),2):
            x=cal[angle][:,[k for k in range(14) if k not in (a,b)]]
            absent.append(np.maximum(x[:,:,a],x[:,:,b]))
    neg=np.quantile(absent,.995)
    pos=np.quantile(np.diagonal(cal[160],axis1=1,axis2=2),.15)
    t=(neg+pos)/2
    with open('common.csv') as f:
        expected={(int(r['split']),int(r['angle'])):r for r in csv.DictReader(f) if r['method']=='bothmin-0-0.75'}
    assert len(expected)==60 and all(abs(float(r['threshold'])-t)<1e-6 for r in expected.values())
    totals={}
    for angle,s in evaluate(records[14:],q[14:],h[14:],bank):
        for split in range(5):
            ids=[(8+4*split+i)%20 for i in range(12)]
            counts=np.zeros(5,dtype=int)
            for a,b in combinations(ids,2):
                x,y=s[:,ids,a],s[:,ids,b]
                pick=np.where((x>=t)&(x>y),a,np.where((y>=t)&(y>x),b,-1))
                known=np.isin(ids,[a,b])
                ok=pick==ids
                counts+=[ok.sum(),((pick>=0)&known&~ok).sum(),(pick[:,~known]>=0).sum(),
                         pick[:,known].size,pick[:,~known].size]
            row=expected[split,angle]
            assert counts.tolist()==[int(row[k]) for k in ['correct','wrong','false_accept']]+[9504,47520],(split,angle,counts,row)
            totals[split,angle]=counts
    def recall(angles):
        return float(np.mean([v[0]/9504 for (_,d),v in totals.items() if d in angles]))
    worst=np.max(list(totals.values()),axis=0)
    assert worst[1]/9504<.01 and worst[2]/47520<.01 and recall([160])>=.85
    assert recall([0])>=.98 and recall(range(0,71,10))>=.8875 and recall([-5,5])>=.8123 and recall([90])>=.512
    summary=dict(rows=len(totals),bytes_per_record=64,bank_bytes=sum(z.nbytes for z in bank),
        payload_sha256=hashlib.sha256(records.tobytes()).hexdigest(),negative=neg,positive=pos,threshold=t,
        recall=recall([160]),correct_per_split=[int(totals[i,160][0]) for i in range(5)],
        earlier=recall(range(0,71,10)),original=recall([0]),near=recall([-5,5]),probe90=recall([90]),
        max_wrong=int(worst[1]),max_false_accept=int(worst[2]))
    print(json.dumps(summary,indent=2))
    Path('verified-common.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(1): run()
