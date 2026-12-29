"""Run from CameraLab after category_drop."""
from category_drop import source_check,split,calibration,threadpool_limits,CATS,run,np,table,save,ROOT
import torch
import torch.nn.functional as F


def adapt(fold,omit,transforms,model,train,refs,views):
    keys={'low':184,'sig':128}
    allowed=set(CATS)-{omit}
    assert allowed==set(refs) and set(views)=={(c,a) for c in allowed for a in (0,45,90,135)}
    base={k:torch.tensor(transforms[fold,'blend',k][:,:n],dtype=torch.float64) for k,n in keys.items()}
    mats={k:v.clone().requires_grad_() for k,v in base.items()}
    blocks=[]
    def append(d,weight):
        block={}
        for k in keys:
            x=F.normalize(torch.tensor(d[k]-model[k+'_mean'],dtype=torch.float64))
            block[k]=torch.cat([F.normalize((x[::4]+x[2::4])/2),x[1::4],x[3::4]])
        blocks.append((block,weight/7))
    for i in range(6):
        append({k:train[k][160*i:160*(i+1)] for k in keys},1/3 if i<3 else 1)
    for cat in sorted(allowed):
        n=len(views[cat,0]['low'])//4
        append(refs[cat],12/(12+n))
        for a in (0,45,90,135):
            assert len(views[cat,a]['low'])==4*n
            append(views[cat,a],n/(12+n)/4)
    assert np.isclose(sum(w for _,w in blocks),1)
    inputs={k:torch.cat([d[k] for d,_ in blocks]) for k in keys}
    sizes=[len(d['low']) for d,_ in blocks]
    for step in range(steps+1):
        parts={k:(inputs[k]@mats[k]).split(sizes) for k in keys}
        codes={k:[] for k in keys}
        loss=0.
        for i,(_,w) in enumerate(blocks):
            logits=0.
            for k,width in keys.items():
                g,p,q=parts[k][i].chunk(3)
                soft=g.tanh()
                hard=(g>=0).double()*2-1
                codes[k].append(hard)
                signs=hard+(soft-soft.detach())
                logits=logits+(F.normalize(torch.stack([p,q]),dim=2)@signs.T)/(2*.05*np.sqrt(width))
            loss=loss-w*.5*sum(logits.log_softmax(dim).diagonal(dim1=1,dim2=2).mean() for dim in (1,2))
        if step==0:
            before=loss.item()
            old={k:torch.cat(v) for k,v in codes.items()}
        if step==steps:
            break
        loss.backward()
        with torch.no_grad():
            for k,m in mats.items():
                scale=base[k].norm()
                delta=m-base[k]-.01*scale*m.grad/m.grad.norm()
                m.copy_(base[k]+delta*min(1.,.10*scale/delta.norm()))
                m.grad=None
    for k,n in keys.items():
        x=mats[k].detach()
        drift=((x-base[k]).norm()/base[k].norm()).item()
        changes=(torch.cat(codes[k])!=old[k]).sum().item()
        assert drift<=.10000001 and np.isfinite(loss.item())
        dest=transforms[fold,'blend',k]
        if not steps:
            assert np.array_equal(x.numpy(),dest[:,:n]) and changes==0
        dest[:,:n]=x.numpy()
        logs.append(dict(fold=fold,category=omit,steps=steps,branch=k,initial=before,
                         final=loss.item(),drift=drift,flips=changes,bits=old[k].numel()))


def record(cat,results):
    for (fold,c,start,om),v in results.items():
        if c!=cat:
            continue
        assert om==cat
        hit,err,right,eligible,wrong,passed,m=v
        key=fold,c,start
        if not steps:
            baseline[key]=hit,err
        h,e=baseline[key]
        for scope,n in [('first',1),('all',len(hit))]:
            row=dict(fold=fold,category=c,start=start,scope=scope,correct=hit[:n].sum(),
                     known=hit[:n].size,unknown=err[:n].sum(),absent=err[:n].size,
                     rank=right[:n].sum(),eligible=eligible[:n].sum(),wrong=wrong[:n].sum(),
                     false_pairs=passed[:n].sum(),pairs=m[:n].sum())
            if not steps:
                prior,=[r for r in control if r['arm']=='excluded' and all(
                    r[k]==str(row[k]) for k in ('fold','category','start','scope'))]
                assert all(str(val)==prior[k] for k,val in row.items())
            rows.append(dict(row,steps=steps,gained=(hit&~h)[:n].sum(),lost=(~hit&h)[:n].sum(),
                             added=(err&~e)[:n].sum(),prevented=(~err&e)[:n].sum()))


if __name__=='__main__':
    torch.set_num_threads(1)
    control=table('category-drop')
    rows,logs,audit,baseline=[],[],[],{}
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        expand=calibration()
        for cat in CATS:
            for steps in (0,24):
                results,checks={},[]
                run(cat,expand,fam,results,checks,projection=adapt)
                record(cat,results)
                audit.extend(dict(r,steps=steps) for r in checks)
                print(cat,steps,logs[-1],flush=True)
                for suffix,data in [('',rows),('-training',logs),('-audit',audit)]:
                    save(ROOT/('type-projection'+suffix+'.csv'),data)
        assert len(rows)==128 and len(logs)==32 and len(audit)==16
