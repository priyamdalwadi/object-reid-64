"""Full-dimensional residual metric, matched positive schedules and negative controls."""
import numpy as np
import torch
from torch.nn import functional as F


def schedule(labels,kind,seed,scope='positive'):
    # Data are grouped by identity with equal images per identity.
    n,m = labels.shape
    rng = np.random.default_rng(seed)
    for step in range(100):
        anchor = rng.integers(m,size=n)
        center = labels[np.arange(n),anchor,None]
        if kind=='chairs':
            mask = (labels.astype(int)-center.astype(int))%2==1
        else:
            mask = labels!=center
        assert mask.any(1).all()
        pos = np.argmax(np.where(mask,rng.random((n,m)),-1),axis=1)
        # For each anchor choose candidates at the positive's view/prefix.
        permitted = labels[None,:,:]==labels[np.arange(n),pos,None,None]
        if scope=='all':
            permitted[:] = True
        elif scope=='balanced':
            anchor_mask = labels[None,:,:]==center[:,:,None]
            permitted = np.where(((np.arange(n)+step)%2==0)[:,None,None],anchor_mask,permitted)
        else:
            assert scope=='positive'
        permitted[np.arange(n),np.arange(n)] = False
        assert (permitted.any(2).sum(1)>=5).all()
        yield (torch.as_tensor(anchor+m*np.arange(n),device='cuda'),
               torch.as_tensor(pos+m*np.arange(n),device='cuda'),
               torch.as_tensor(permitted,device='cuda'),
               torch.as_tensor(rng.random(n),device='cuda'))


def train(x,queries,labels,ds,seed,hard,scope='positive',export=None):
    torch.manual_seed(seed)
    n,m = labels.shape
    assert n*m==len(x)
    d = x.shape[1]
    v = torch.nn.Linear(d,64,bias=False,device='cuda')
    u = torch.nn.Linear(64,d,bias=False,device='cuda')
    torch.nn.init.zeros_(u.weight)
    optimizer = torch.optim.AdamW([v.weight,u.weight],lr=.001,weight_decay=.01)
    def transform(z):
        return F.normalize(z+u(v(z)),dim=1)
    gaps = []
    same = []
    cam = torch.as_tensor(np.unique(labels,return_inverse=True)[1].reshape(-1),device=x.device)
    negatives = []
    idx = torch.arange(n,device='cuda')
    for a,p,allowed,draw in schedule(labels,ds,seed,scope):
        z = transform(x)
        with torch.no_grad():
            scores = (z[a]@z.T).view(n,n,m).masked_fill(~allowed,-torch.inf)
            best,which = scores.max(2)
            order = best.argsort(dim=1,descending=True,stable=True)
            count = 5 if hard else best.isfinite().sum(1)
            neg = order[idx,(draw*count).long()]
            chosen = m*neg+which[idx,neg]
            assert (neg!=idx).all() and best[idx,neg].isfinite().all()
            negatives.append(neg)
            same.append(cam[chosen]==cam[a])
        gap = (z[a]*(z[p]-z[chosen])).sum(1)
        loss = F.softplus(-gap/.1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        gaps.append(gap.detach().mean())
    with torch.no_grad():
        z = transform(x)
        c = z.reshape(n,m,-1).mean(1)
        c = c-c.mean(0)
        eig = torch.linalg.eigvalsh(c@c.T).clamp_min(0)
        prob = eig/eig.sum()
        effective = (-(prob*prob.clamp_min(1e-12).log()).sum()).exp()
        result = transform(queries)
        assert torch.isfinite(result).all() and torch.allclose(result.norm(dim=1),torch.ones(len(result),device='cuda'),atol=1e-5)
        if export is not None:
            np.savez(export,u=u.weight.cpu().numpy(),v=v.weight.cpu().numpy())
        log = dict(anchor_share=torch.cat(same).float().mean().item(),gap_first10=torch.stack(gaps[:10]).mean().item(),
                   gap_last10=torch.stack(gaps[-10:]).mean().item(),
                   negative_ids=torch.cat(negatives).unique().numel(),
                   mean_negative_ids=float(np.mean([len(set(row)) for row in torch.stack(negatives).T.cpu().tolist()])),
                   id_spread=(c.square().sum()/n).item(),effective_rank=effective.item())
        return result.cpu().numpy(),log
