"""Compare a separate replay to the published tables."""
from pathlib import Path
import csv,sys,json,hashlib,platform
from importlib.metadata import version

def compare(root):
    out={}
    for name in ['gray-controls','matched43','matched43-pairs','summary43']:
        def rows(folder):
            with open(folder/(name+'.csv'),newline='') as stream:
                return list(csv.DictReader(stream))
        a,b=rows(Path('.')),rows(root)
        assert len(a)==len(b) and a
        diff=max(abs(float(x.get('cutoff',0))-float(y.get('cutoff',0))) for x,y in zip(a,b))
        n=sum({k:v for k,v in x.items() if k!='cutoff'}!={k:v for k,v in y.items() if k!='cutoff'} for x,y in zip(a,b))
        out[name]=dict(rows=len(a),non_cutoff_mismatches=n,max_cutoff_delta=diff)
    return out

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def environment(root):
    import torch,cv2
    hub=Path(torch.hub.get_dir())
    paths=['coil.zip','features/coil-100.zip','features/aloi_grey_red4_view.tar','features/aloi_mask4.tar',
           'features/aloi_red4_view.tar','models/siglip2/config.json','models/siglip2/model.safetensors']
    files={x:sha(root/x) for x in paths}
    for x in ['facebookresearch_dino_main/vision_transformer.py','facebookresearch_dino_main/utils.py',
              'checkpoints/dino_deitsmall8_pretrain.pth']:
        files[x]=sha(hub/x)
    return dict(python=platform.python_version(),os=platform.system(),opencv=cv2.__version__,
                cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),sha256=files,
                packages={k:version(k) for k in 'torch torchvision transformers numpy scikit-learn scikit-image scipy threadpoolctl'.split()})
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    assert root!=Path.cwd()
    print(json.dumps(dict(environment=environment(root),comparison=compare(root)),indent=2))
