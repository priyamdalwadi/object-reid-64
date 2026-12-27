"""Extract public frozen visual features for 14 calibration and 20 evaluation objects."""
import os
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1')
import sys
from pathlib import Path
from extract_texture import images,torch,F
from torchvision.models import resnet50
from transformers import SiglipVisionModel,CLIPVisionModelWithProjection
import numpy as np

def load(name):
    if name=='resnet':
        m=resnet50()
        m.load_state_dict(torch.load(Path(torch.hub.get_dir())/'checkpoints/resnet50-0676ba61.pth',weights_only=True,map_location='cpu'))
        return m,[.485,.456,.406],[.229,.224,.225]
    if name=='siglip2':
        return SiglipVisionModel.from_pretrained('models/siglip2'),[.5]*3,[.5]*3
    return CLIPVisionModelWithProjection.from_pretrained('models/clip'),[.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711]

@torch.inference_mode()
def extract(name,source=images,output=None):
    model,mean,scale=load(name)
    model.cuda().eval()
    print(name,sum(p.numel()*p.element_size() for p in model.parameters()))
    mean=torch.tensor(mean,device='cuda')[None,:,None,None]
    scale=torch.tensor(scale,device='cuda')[None,:,None,None]
    result=[]
    if name=='resnet':
        trunk=torch.nn.Sequential(*list(model.children())[:-1])
    for pix in source():
        chunks=[]
        for batch in torch.from_numpy(pix).split(24):
            x=batch[:,None].cuda().float()/255
            def prep(y):
                return (F.interpolate(y,size=224,mode='bilinear',align_corners=False)-mean)/scale
            if name=='resnet':
                p=trunk(prep(x)).flatten(1)
                logits=model.fc(p)
                y=torch.cat([F.normalize(p),F.normalize(logits-logits.mean(1,keepdim=True))],1)
            else:
                values=model(torch.cat([prep(x),prep(F.pad(x,[13]*4))]))
                emb=values.pooler_output if name=='siglip2' else values.image_embeds
                y=F.normalize(F.normalize(emb).reshape(2,len(x),-1).mean(0))
            chunks.append(y.cpu().numpy())
        result.append(np.concatenate(chunks))
    np.save(f'features/{output or name}.npy',np.stack(result))
    print('done',name)
if __name__=='__main__':
    torch.set_num_threads(4)
    for name in sys.argv[1:]: extract(name)
