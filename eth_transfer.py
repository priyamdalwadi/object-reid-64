"""Single fixed-fold ETH-80 evaluation after development selection."""
from relative_shape import (np,BASE,ROOT,csv,run,calibrate,audit,threadpool_limits,
                            development,heads_for,mix,select)
from relative_inputs import prepare,resize
from query_warp import transform,features
from candidate import build
from eth_input import load_eth
from eth_metrics import report
from validation_extract import torch,Dinov2Model,SiglipVisionModel,embeddings


@torch.inference_mode()
def extract(j):
    ids,classes,im,m=load_eth()
    assert len(set(ids))==80
    images=im.reshape(-1,256,256,3)
    masks=m.reshape(-1,256,256)
    bounds,p,pixels=prepare(images,masks)
    keys=[a[:,1].astype(int)*256+a[:,2] for a in pixels]
    v=np.column_stack([bounds[:,j],np.zeros((len(p),4))])
    c=dict(p=p,v=v,valid=p[:,0,0]>0)
    assert np.array_equal(c['valid'],[len(k)>0 for k in keys])
    dino=Dinov2Model.from_pretrained('models/dinov2-base',local_files_only=True).cuda().eval()
    sig=SiglipVisionModel.from_pretrained('models/siglip2',local_files_only=True).cuda().eval()
    for prefix,r in [('',1),('thin_',.5),('wide_',2)]:
        frames=np.stack([resize(a,b,r) for a,b in zip(images,masks)])
        c[prefix+'low'],c[prefix+'sig']=embeddings(dino,sig,frames)
    return classes,keys,c


class Transfer:
    def __init__(self):
        self.rows=list(csv.DictReader((BASE/'relative-shape.csv').open()))
        self.q=select(self.rows)
        self.j=(0,10,25).index(self.q)
        self.done=False

    def palette(self,i,held,lookup,keys):
        if i==0:
            assert held is None
            self.lookup=lookup

    def score(self,i,fit,bank,ref,final,scale,model,support,patch,setup,parts,params):
        if i:
            return
        heads=heads_for(fit)
        block,t,h=calibrate(mix(heads,bank))
        for scope,n in [('first',1),('all',140)]:
            row,=[r for r in self.rows if r['panel']=='0' and r['scope']==scope and
                  r['style']=='canonical' and int(r['q'])==self.q]
            assert (t,h)==(float(row['t']),float(row['h']))
            assert all(int(row[k])==v for k,v in audit(block[:n],'sum',t,h).items())
        print('Verified development fold',i,'q',self.q,'gates',t,h,flush=True)
        classes,keys,c=extract(self.j)
        raw=dict(low=c['low'],sig=c['sig'],lab=c['p'][:,:,:4].reshape(-1,16))
        pack=build(ref,raw,np.arange(320),c,final,dict(pyramid=model['pyramid']))
        pack=(dict(pack[0],extra_rows=True,palette_metric='twins-enum-mean'),*pack[1:])
        assert pack[-1].nbytes==64*80
        hist=np.stack([np.bincount(self.lookup[k],minlength=32)/max(1,len(k)) for k in keys])
        side=[]
        for prefix in ('','thin_','wide_'):
            data=dict(raw,**{k:c[prefix+k] for k in final})
            v,_=transform(ref,data,4,.5)
            side.append({k:v[k][1::2] for k in final})
        main=features(pack,hist,pack,hist[1::2],side,final,scale)
        cand=features(pack,hist,support,patch,setup,final,scale)
        query=[features(p,b,pack,hist[1::2],side,m,scale,True)
               for (p,b,_,_),m in zip(parts,params)]
        scores,=mix(heads,[(main,cand,query)])
        np.savez(ROOT/'eth-frozen.npz',scores=scores,t=t,h=h,classes=classes)
        totals,_,_=report(scores,t,h,classes)
        print(totals,flush=True)
        self.done=True


if __name__=='__main__':
    with threadpool_limits(1):
        transfer=Transfer()
        ids,bounds,p,pixels=development()
        run(external=transfer,relative=(ids,bounds[:,transfer.j],p,pixels))
        assert transfer.done
