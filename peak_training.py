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
        for k in ([None] if arm.startswith('pooled') else np.unique(category[present])):
            use=present if k is None else present&(category==k)
            rank=(use.sum()+19)//20
            cutoff=np.partition(peak[use],-rank)[-rank]
            neg=use&(peak>=cutoff)
            if 'every' in arm:
                tops=np.full(240,-np.inf)
                np.maximum.at(tops,ids[use],peak[use])
                neg=use&(peak==tops[ids])
                assert set(ids[neg])==set(ids[use])
            pos=use&valid
            assert neg.sum()>=rank and pos.any()
            assert not (neg&~present).any()
            n=neg.sum()
            mass=wd[use[valid]]
            x=good[pos,None,:]-bad[None,neg,:]
            delta.append(x.reshape(-1,x.shape[-1]))
            counts=np.bincount(ids[neg],minlength=240)
            if 'every' in arm or 'equal' in arm:
                share=1/(counts[ids[neg]]*np.count_nonzero(counts))
                assert np.isclose(share.sum(),1)
                weights.append((mass[:,None]*share).ravel())
            else:
                share=np.full(n,1/n)
                weights.append(np.repeat(mass/n,n))
            influence=np.bincount(ids[neg],weights=share,minlength=240)
            if 'every' in arm or 'equal' in arm:
                assert np.allclose(influence[counts>0],1/np.count_nonzero(counts))
            frac=np.bincount(category[neg],weights=share,minlength=4)
            distribution=np.bincount(category[neg],minlength=4)
            selection.append(dict(category=self.cat,fold=self.fold,arm=arm,excluded=group,
                type='all' if k is None else k,probes=use.sum(),selected=n,
                sources=(counts>0).sum(),max_share=influence.max(),
                effective=1/(influence@influence),chair_mass=frac[0],table_mass=frac[1],
                sofa_mass=frac[2],lamp_mass=frac[3],
                chairs=distribution[0],tables=distribution[1],sofas=distribution[2],
                lamps=distribution[3],mass=mass.sum()))
        assert np.isclose(sum(w.sum() for w in weights),wd.sum())
        return np.vstack(delta),np.concatenate(weights)


def run(learner=Peak,prefix="peak-training",archive_name="paired-rejection",controls=Peak.arms[:3]):
    global selection
    selection=[]
    pr.logs=[]
    out=defaultdict(list)
    fusion.rows,fusion.audit=[],[]
    archive=table(archive_name)
    for cat in CATS:
        for fold in range(2):
            cb,tests=read(cat,fold)
            with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
                extra=[]
                for j,v in enumerate(cb+tests):
                    buf=z[f'buf{j}']
                    assert sha256(buf.tobytes()).hexdigest()==base[f'order{j}']
                    extra.append(details(v,buf,z[f'q{j}']))
            fusion.study(cat,fold,extra,out,learner(cb,cat,fold))
            for row in fusion.rows[-8*len(learner.arms):]:
                control=row['width'] in controls
                ref,=[r for r in archive if r['width']==(row['width'] if control else controls[0])
                      and all(r[k]==str(row[k]) for k in ('category','fold','start','scope'))]
                keys=['eligible','false_pairs','pairs','known','absent']
                if control:
                    keys+=['wrong','unknown','correct']
                assert all(str(row[k])==ref[k] for k in keys)
            print(cat,fold,'verified',flush=True)
    assert len(fusion.rows)==64*len(learner.arms)
    save(ROOT/(prefix+'.csv'),fusion.rows)
    save(ROOT/(prefix+'-cal.csv'),fusion.audit)
    save(ROOT/(prefix+'-selection.csv'),selection)
    audit(out,prefix,learner.arms)


if __name__=='__main__':
    selection=[]
    with threadpool_limits(1):
        run()
