"""Local GPU extraction. No photos or per-object descriptors for release."""
from patch_stats import (picture,cv2,torch,F,HASH,Dinov2Model,digest,Path,ThreadPoolExecutor,
    ROOT,defaultdict,time,np,normalize,save,read)
from unicom_extract import records


def pool(a,b,ma,mb):
    sim=(a@b.transpose(1,2))/.07
    sim=sim.masked_fill(~(ma[:,:,None]&mb[:,None,:]),-1e6)
    prob=sim.softmax(1)*sim.softmax(2)
    def reduce(z,weight,mask):
        w=F.normalize(weight*mask,p=1,dim=1)
        x=F.normalize((z*w[:,:,None]).sum(1),dim=1)
        return x,1/w.square().sum(1)
    return reduce(a,prob.sum(2),ma),reduce(b,prob.sum(1),mb)


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    rows=records()
    for i in range(0,len(rows),4):
        group=rows[i:i+4]
        assert len(set(r['spin'] for r in group))==1
        assert [int(r['degrees'])%90 for r in group]==[int(group[0]['degrees'])%90]*4
        assert all((int(group[k+2]['degrees'])-int(group[k]['degrees']))%360==180 for k in [0,1])
    folder=Path('models/dinov2-base')
    assert digest(folder/'model.safetensors')==HASH
    net=Dinov2Model.from_pretrained(folder,local_files_only=True).cuda().eval()
    mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    cache=read('patch-stats')
    parts=defaultdict(list)
    start=time.perf_counter()
    with ThreadPoolExecutor(4) as workers:
        for i in range(0,len(rows),16):
            rgb=np.stack(list(workers.map(picture,rows[i:i+16])))
            x=F.avg_pool2d(torch.from_numpy(rgb).cuda().permute(0,3,1,2).float()/255,2)
            fg=x.amin(1,keepdim=True)*255<235
            mask=F.avg_pool2d(fg.float(),14).flatten(1)>=.5
            assert mask.any(1).all()
            parts['count'].append(mask.sum(1).cpu().numpy())
            parts['thin'].append((2*fg.any(2).sum(2)<fg.any(3).sum(2)).flatten().cpu().numpy())
            out=net((x-mu)/sd,output_hidden_states=True)
            parts['cls'].append(F.normalize(out.last_hidden_state[:,0]).cpu().numpy())
            for j in [6,12]:
                z=F.normalize(net.layernorm(out.hidden_states[j])[:,1:],dim=-1)
                single=F.normalize((z*mask[:,:,None]).sum(1),dim=1)
                parts['mean'+str(j)].append(single.cpu().numpy())
                u=torch.arange(len(x),device='cuda').reshape(-1,4)[:,:2].flatten()
                v=u+2
                (a,na),(b,nb)=pool(z[u],z[v],mask[u],mask[v])
                (bb,_),(aa,_)=pool(z[v],z[u],mask[v],mask[u])
                assert torch.allclose(a,aa,atol=2e-6) and torch.allclose(b,bb,atol=2e-6)
                order=torch.cat([u,v]).argsort()
                parts['weighted'+str(j)].append(torch.cat([a,b])[order].cpu().numpy())
                parts['eff'+str(j)].append(torch.cat([na,nb])[order].cpu().numpy())
            if i%1024==0:
                print(i,round(time.perf_counter()-start,2),flush=True)
    values={k:np.concatenate(v) for k,v in parts.items()}
    print('seconds',time.perf_counter()-start,flush=True)
    assert np.array_equal(values['count'][:6024],cache['count'].ravel())
    for name in ['cls','mean6','mean12','weighted6','weighted12']:
        assert np.allclose(np.linalg.norm(values[name],axis=1),1)
        if name in ['cls','mean6','mean12']:
            assert (normalize(cache[name])*values[name][:6024]).sum(1).min()>.9999
    logs=[]
    for j in [6,12]:
        eff=values['eff'+str(j)]
        assert ((eff>=.999)&(eff<=values['count']+.001)).all()
        for angle in range(0,360,45):
            for flag in [0,1]:
                ix=np.array([int(r['degrees'])==angle for r in rows])&(values['thin']==flag)
                if ix.any():
                    logs.append(dict(block=j,angle=angle,thin=flag,n=ix.sum(),
                        tokens=values['count'][ix].sum(),effective=eff[ix].sum()))
    save(ROOT/'mutual-support.csv',logs)
    np.savez(ROOT/'mutual.npz',sha=[r['sha256'] for r in rows],**values)


if __name__=='__main__':
    main()
