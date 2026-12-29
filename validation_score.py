"""Apply the frozen 25% maximum matcher to separate panels."""
from validation_audit import selection
from turn_input import load,cv2
from query_warp import (np,csv,BASE,ROOT,threadpool_limits,run,combine,corrected,
                        calibrate,audit,features,frames,transform,subset,MASK)
from candidate import build
from soft_tail import fit_arm


def mix(heads,bank):
    a,b=[corrected(head,bank,rule,**kwargs) for head,rule,kwargs in heads]
    result=[]
    for (data,_,_),x,y in zip(bank,a,b):
        ok=data[1]
        assert np.array_equal(x!=MASK,ok) and np.array_equal(y!=MASK,ok)
        z=np.full_like(x,MASK)
        z[ok]=.75*x[ok]+.25*y[ok]
        assert np.isfinite(z[ok]).all()
        result.append(z)
    return result


class Locked:
    def __init__(self):
        self.scores=[]
        self.gates=[]
        self.lookup={}
        self.rows={(int(r['panel']),r['scope']):r for r in csv.DictReader(
            (BASE/'score-mix.csv').open()) if r['family']=='asinh' and r['w']=='0.25'}
        self.cache=dict(np.load(ROOT/'validation-input.npz'))
        ids=self.cache['ids']
        assert ids.shape==(3,140) and set(ids.ravel())==set(selection())
        self.keys=[]
        im,mask=load(ids.ravel())
        for image,m in zip(im.reshape(-1,144,192,3),mask.reshape(-1,144,192)):
            keep=cv2.erode(m,np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
            lab=cv2.cvtColor(image,cv2.COLOR_BGR2Lab)[keep]
            if len(lab)<8:
                lab=lab[:0]
            self.keys.append(lab[:,1].astype(int)*256+lab[:,2])
        assert np.array_equal(self.cache['valid'],[len(k)>0 for k in self.keys])

    def palette(self,i,held,lookup,keys):
        assert held is None and i not in self.lookup
        self.lookup[i]=lookup

    def score(self,i,fit,bank,ref,final,scale,model,support,patch,setup,parts,params):
        assert i==len(self.scores)
        heads=[]
        for rule,a in [('native',1),(np.max,2)]:
            head,kwargs=fit_arm([combine(d,rule) for d in fit],None,None,('asinh',a),{})
            heads.append((head,rule,kwargs))
        block,t,h=calibrate(mix(heads,bank))
        for scope,n in [('first',1),('all',140)]:
            row=self.rows[i,scope]
            assert (t,h)==(float(row['t']),float(row['h']))
            assert all(int(row[k])==v for k,v in audit(block[:n],'sum',t,h).items())
        self.gates.append((t,h))
        c=self.cache
        ix=frames(np.arange(i*140,(i+1)*140))
        raw=dict(low=c['low'],sig=c['sig'],lab=c['p'][:,:,:4].reshape(-1,16))
        pack=build(ref,raw,ix,c,final,dict(pyramid=model['pyramid']))
        pack=(dict(pack[0],extra_rows=True,palette_metric='twins-enum-mean'),*pack[1:])
        assert pack[-1].nbytes==64*140
        hist=np.stack([np.bincount(self.lookup[i][self.keys[j]],minlength=32)/
                       max(1,len(self.keys[j])) for j in ix])
        side=[]
        for prefix in ('','thin_','wide_'):
            data=dict(raw,**{k:c[prefix+k] for k in final})
            v,_=transform(ref,subset(data,ix),4,.5)
            side.append({k:v[k][1::2] for k in final})
        main=features(pack,hist,pack,hist[1::2],side,final,scale)
        cand=features(pack,hist,support,patch,setup,final,scale)
        query=[features(p,b,pack,hist[1::2],side,m,scale,True)
               for (p,b,_,_),m in zip(parts,params)]
        self.scores.extend(mix(heads,[(main,cand,query)]))
        print('Completed panel',i,flush=True)


if __name__=='__main__':
    from validation_metrics import report
    with threadpool_limits(1):
        lock=Locked()
        run(external=lock)
        assert len(lock.scores)==3
        np.savez(ROOT/'locked-scores.npz',scores=lock.scores,gates=lock.gates)
        report(lock.scores,lock.gates)
