"""Local inference from tensor data only. See trendyol.md for model credit."""
from haar_extract import rows,table,ROOT,np,Path,ThreadPoolExecutor,cv2
from patch_stats import picture,torch,F,digest
from PIL import Image
from safetensors.torch import load_file
import time

SHA='5ba54402e876cd9b0461f8d203771ae8b576123e9501f2165ff7b73ab69e81ce'


def manifest():
    items=rows()+[r for r in table('final-eligible') if r['role']=='ref']
    assert len(items)==len(set((r['spin'],int(r['degrees'])) for r in items))==7176
    return items


def encoder():
    file=Path('models/trendyol-v21.safetensors')
    assert digest(file)==SHA
    weights=load_file(str(file),device='cuda:0')
    used=set()
    def tensor(k):
        used.add(k)
        return weights[k]
    def backbone(k):
        return tensor('model.backbone.model.'+k)
    assert backbone('mask_token').shape==(1,768)
    assert tensor('model.feature.1.num_batches_tracked').ndim==0
    p=tensor('model.pooling.p').item()
    assert weights['model.pooling.p'].ndim==0 and np.isfinite(p) and abs(p-2.8727)<1e-4
    print('stored GeM',p,flush=True)
    position=backbone('pos_embed')
    grid=position[:,1:].reshape(1,37,37,768).permute(0,3,1,2)
    grid=F.interpolate(grid,scale_factor=16.1/37,mode='bicubic',align_corners=False)
    positions=torch.cat([position[:,:1],grid.flatten(2).transpose(1,2)],dim=1)
    def apply(x,explicit=False):
        def linear(a,name):
            return F.linear(a,backbone(name+'.weight'),backbone(name+'.bias'))
        def norm(a,name):
            return F.layer_norm(a,(768,),backbone(name+'.weight'),backbone(name+'.bias'),1e-6)
        n=len(x)
        x=F.conv2d(x,backbone('patch_embed.proj.weight'),backbone('patch_embed.proj.bias'),stride=14)
        x=torch.cat([backbone('cls_token').expand(n,-1,-1),x.flatten(2).transpose(1,2)],1)+positions
        for j in range(12):
            prefix=f'blocks.{j}.'
            qkv=linear(norm(x,prefix+'norm1'),prefix+'attn.qkv')
            q,k,v=qkv.reshape(n,257,3,12,64).permute(2,0,3,1,4)
            if explicit:
                y=((q@k.transpose(-1,-2))/8).softmax(-1)@v
            else:
                y=F.scaled_dot_product_attention(q,k,v)
            x=x+linear(y.transpose(1,2).reshape(n,257,768),prefix+'attn.proj')*backbone(prefix+'ls1.gamma')
            y=F.gelu(linear(norm(x,prefix+'norm2'),prefix+'mlp.fc1'))
            x=x+linear(y,prefix+'mlp.fc2')*backbone(prefix+'ls2.gamma')
        patches=norm(x,'norm')[:,1:].clamp_min(1e-6)
        y=patches.pow(p).mean(1).pow(1/p)
        y=F.linear(y,tensor('model.feature.0.weight'))
        y=F.batch_norm(y,*[tensor('model.feature.1.'+a) for a in
                          ['running_mean','running_var','weight','bias']],training=False)
        assert set(weights)==used
        return F.normalize(y)
    return apply


def prep(r):
    return np.asarray(Image.fromarray(picture(r)).resize((224,224),Image.Resampling.BILINEAR))


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    apply=encoder()
    items=manifest()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    parts=[]
    start=time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(items),32):
            a=torch.from_numpy(np.stack(list(pool.map(prep,items[i:i+32])))).cuda()
            x=(a.permute(0,3,1,2).float()/255-mean)/std
            y=apply(x)
            if i==0:
                agreement=(apply(x[:1],True)*y[:1]).sum().item()
                print('explicit vs batch',agreement,flush=True)
                assert agreement>.99999
            parts.append(y.cpu().numpy())
            if i%1024==0:
                print(i,time.perf_counter()-start,flush=True)
    v=np.vstack(parts)
    assert v.shape==(7176,256) and np.allclose(np.linalg.norm(v,axis=1),1)
    print(torch.__version__,torch.cuda.get_device_name(),len(v),time.perf_counter()-start,flush=True)
    np.savez(ROOT/'trendyol.npz',vectors=v,sha=[r['sha256'] for r in items],model=SHA)


if __name__=='__main__':
    run()
