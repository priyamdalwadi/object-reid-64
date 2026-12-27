"""Separate CLIP screen. Never feed screening embeddings to the matcher."""
import random
from itertools import combinations
from pathlib import Path
from hard38 import IDS,ROOT,aloi,np,csv
from rgb30 import preprocess,selected

def sample(seed,exclude,plan):
    ids=random.Random(seed).sample(sorted(set(range(1,1001))-set(exclude)),60)
    assert ids==[int(n) for line in Path(plan).read_text(encoding='utf8').splitlines()
                 if line.startswith('    ') for n in line.split()]
    return ids

NEW=sample(41,IDS+aloi.IDS,'review-41.md')

def screen(ids,stem):
    import torch
    from torch.nn import functional as F
    from transformers import CLIPVisionModelWithProjection
    def first(name):
        out={}
        for (i,j),v in selected(ROOT/name,ids):
            if j==0: out[i]=v
        return out
    masks=first('aloi_mask4.tar')
    images=first('aloi_red4_view.tar')
    pix=np.stack([preprocess(images[i],masks[i])[0] for i in ids])
    with torch.inference_mode():
        m=CLIPVisionModelWithProjection.from_pretrained('models/clip').cuda().eval()
        x=torch.from_numpy(pix).permute(0,3,1,2).float().cuda()/255
        x=F.interpolate(x,size=224,mode='bilinear',align_corners=False)
        y=(x-x.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None])/x.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        z=F.normalize(m(y).image_embeds)
        s=(z@z.T).cpu().numpy()
    used=set()
    with open(stem+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['a','b','cosine'])
        for i,j in sorted(combinations(range(len(ids)),2),key=lambda pair:-s[pair]):
            if i in used or j in used: continue
            used.update((i,j))
            w.writerow([ids[i],ids[j],float(s[i,j])])
            if len(used)==20:break

if __name__=='__main__':
    screen(NEW,'screen41')
