"""Run from CameraLab after paired_rejection."""
import paired_rejection as pr
from paired_rejection import (read,CATS,np,inputs,path,sha256,table,save,ROOT,details,
                              threadpool_limits,defaultdict,fusion,audit)


class Peak(pr.Paired):
    arms=('base15','double15','pair15','type15','pooled15')

    def mine(self,arm,group,peak,valid,good,bad,wd):
        ids=np.arange(len(valid))//2%240
        category=np.maximum(ids//40-2,0)
        present=np.isfinite(peak)
        assert np.all(present[valid])
        delta,weights=[],[]
        for k in ([None] if arm=='pooled15' else np.unique(category[present])):
            use=present if k is None else present&(category==k)
            rank=(use.sum()+19)//20
            cutoff=np.partition(peak[use],-rank)[-rank]
            neg=use&(peak>=cutoff)
            pos=use&valid
            assert neg.sum()>=rank and pos.any()
            assert not (neg&~present).any()
            n=neg.sum()
            mass=wd[use[valid]]
            x=good[pos,None,:]-bad[None,neg,:]
            delta.append(x.reshape(-1,x.shape[-1]))
            weights.append(np.repeat(mass/n,n))
            counts=np.bincount(ids[neg])
            distribution=np.bincount(category[neg],minlength=4)
            selection.append(dict(category=self.cat,fold=self.fold,arm=arm,excluded=group,
                type='all' if k is None else k,probes=use.sum(),selected=n,
                sources=(counts>0).sum(),max_share=counts.max()/n,
                chairs=distribution[0],tables=distribution[1],sofas=distribution[2],
                lamps=distribution[3],mass=mass.sum()))
        assert np.isclose(sum(w.sum() for w in weights),wd.sum())
        return np.vstack(delta),np.concatenate(weights)


def run():
    pr.logs=[]
    out=defaultdict(list)
    fusion.rows,fusion.audit=[],[]
    archive=table('paired-rejection')
    for cat in CATS:
        for fold in range(2):
            cb,tests=read(cat,fold)
            with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
                extra=[]
                for j,v in enumerate(cb+tests):
                    buf=z[f'buf{j}']
                    assert sha256(buf.tobytes()).hexdigest()==base[f'order{j}']
                    extra.append(details(v,buf,z[f'q{j}']))
            fusion.study(cat,fold,extra,out,Peak(cb,cat,fold))
            for row in fusion.rows[-40:]:
                control=row['width'] in Peak.arms[:3]
                ref,=[r for r in archive if r['width']==(row['width'] if control else 'base15')
                      and all(r[k]==str(row[k]) for k in ('category','fold','start','scope'))]
                keys=['eligible','false_pairs','pairs','known','absent']
                if control:
                    keys+=['wrong','unknown','correct']
                assert all(str(row[k])==ref[k] for k in keys)
            print(cat,fold,'verified',flush=True)
    assert len(fusion.rows)==320
    save(ROOT/'peak-training.csv',fusion.rows)
    save(ROOT/'peak-training-cal.csv',fusion.audit)
    save(ROOT/'peak-training-selection.csv',selection)
    audit(out,'peak-training',Peak.arms)


if __name__=='__main__':
    selection=[]
    with threadpool_limits(1):
        run()
