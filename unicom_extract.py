"""Local extraction only. See unicom.md for pinned model."""
from patch_stats import load,table,picture,cv2,digest,Path,ROOT,ThreadPoolExecutor,np,normalize
from PIL import Image
import onnxruntime as ort
import time


def records():
    rows=load(True)[0]+[r for r in table('final-eligible') if r['role']=='ref']
    assert len(rows)==6216 and len(set((r['spin'],r['degrees']) for r in rows))==6216
    return rows


def prepare(row):
    im=Image.fromarray(picture(row))
    assert im.size==(448,448) and im.mode=='RGB'
    return np.asarray(im.resize((224,224),Image.Resampling.BICUBIC))


def main():
    cv2.setNumThreads(1)
    path=Path('models/unicom-b32.onnx')
    assert digest(path)=='15ed6fdb6c3e027e0c838ec02498615e16b3d0933748671da98c184664b0f05b'
    rows=records()
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=6
    session=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
    inp,=session.get_inputs()
    out,=session.get_outputs()
    assert inp.shape[1:]==[3,224,224] and out.shape[1:]==[512] and inp.type=='tensor(float)'
    mean=np.array([.48145466,.4578275,.40821073],'f')
    sd=np.array([.26862954,.26130258,.27577711],'f')
    parts=[]
    start=time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(rows),16):
            rgb=np.stack(list(pool.map(prepare,rows[i:i+16])))
            x=np.ascontiguousarray(((rgb.astype('f')/255-mean)/sd).transpose(0,3,1,2))
            y=session.run(None,{inp.name:x})[0]
            assert y.shape==(len(x),512) and np.isfinite(y).all() and np.linalg.norm(y,axis=1).min()>1e-8
            if i==0:
                one=session.run(None,{inp.name:x[:1]})[0]
                agreement=(normalize(one)*normalize(y[:1])).sum()
                print('batch cosine',agreement,flush=True)
                assert agreement>.9999
            parts.append(normalize(y))
            if i%1024==0:
                print(i,time.perf_counter()-start,flush=True)
    a=np.vstack(parts)
    assert np.allclose(np.linalg.norm(a,axis=1),1)
    print('total',len(a),time.perf_counter()-start,ort.__version__,flush=True)
    np.savez(ROOT/'unicom.npz',vectors=a,sha=[r['sha256'] for r in rows])


if __name__=='__main__':
    main()
