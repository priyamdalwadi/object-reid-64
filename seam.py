"""Use a common seam and assignment for all comparison channels."""
from surface import (experiment,split,coverage,read,datasets,np,save,ROOT,threadpool_limits,
                     groups,table,Path,cv2,crop,ThreadPoolExecutor)
from look_data import pack,compare,subset


def describe(row):
    lab,edge,mask=crop(cv2.imread(str(Path('abo')/row['file'])),regions=True)
    height,width=mask.shape
    def part(x,y,n=2):
        fields=[]
        for idx in np.array_split(np.arange(height),n):
            m=mask[idx,x:y]
            if m.sum()<8:
                fields.extend([0]*4)
            else:
                color=lab[idx,x:y][m].mean(0)
                value=np.r_[color,3*edge[idx,x:y][m].mean()]
                fields.extend(1+np.rint(value*254/255).clip(0,254))
        return np.array(fields,'u1')
    fields=[part(0,width,4),part(0,width)]
    for f in (.5,1/3,2/3):
        j=round(width*f)
        fields.extend([part(0,j),part(j,width)])
    return np.concatenate(fields)


def factory(train,arm,logs):
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    def inputs(d):
        a=d['lab']
        original=pack(model,dict(d,lab=a[:,:16]),2)
        base=np.frombuffer(original,'u1').reshape(-1,64)
        pooled=np.tile(a[:,16:24],(1,2))
        full=pack(model,dict(d,lab=pooled),2)
        q=subset(d,slice(1,None,2))
        if arm=='pooled':
            blob=full
        else:
            tail=a[::2,16:24].reshape(-1,16)
            blob=np.hstack([base[:,:48],tail]).tobytes()
        g=np.frombuffer(blob,'u1').reshape(-1,64)
        assert np.array_equal(base[:,:48],g[:,:48])
        def match(b):
            return compare(model,blob,dict(q,lab=b))[1]
        x=match(pooled[1::2])
        if arm=='pooled':
            assert (x[:,:,-1]>0).all()
            return x
        winner=np.full(x.shape[:2],6)
        loss=np.full(x.shape[:2],np.inf)
        for j in range(1 if arm=='center' else 3):
            pair=a[1::2,24+16*j:40+16*j].reshape(-1,2,8)
            for flip in (0,1):
                b=pair[:,::1-2*flip].reshape(-1,16)
                v=match(b)
                valid=((b[:,None,::4]>0)&(g[None,:,48::4]>0)).reshape(*loss.shape,2,2)
                ok=valid.any(3).all(2)
                cover=v[:,:,-1]
                cost=v[:,:,2:6].mean(2)+np.log(256)*(1-cover)
                update=ok&((cost<loss)|((cost==loss)&(cover>x[:,:,-1])))
                x[update]=v[update]
                loss[update]=cost[update]
                winner[update]=2*j+flip
        assert (x[:,:,-1]>0).all() and np.isfinite(x).all()
        same=np.arange(len(x))[:,None]//2==np.arange(len(g))
        batch=sum(r['arm']==arm for r in logs)//2
        for name,m in [('mate',same),('other',~same)]:
            counts=np.bincount(winner[m],minlength=7)
            logs.append(dict(arm=arm,batch=batch,kind=name,n=int(m.sum()),
                        partial=int((x[:,:,14][m]<1).sum()),fallback=counts[6],
                        **{'choice'+str(i):counts[i] for i in range(6)}))
        return x
    return inputs


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    index={(r['spin'],int(r['degrees'])):r for name in
           ['quarter-known','quarter-absent','transfer-sample','opposite'] for r in table(name)}
    records=[index[k,j] for g in groups() for k in g for j in (0,90,180,270)]
    panels=[('original',old,old['lab'][:,None])]
    for i,cat,_,data,_ in datasets():
        if i>=6:
            items=[r for r in table('final-eligible') if r['category']==cat and r['role']!='ref']
            assert len(items)==len(data['lab'])==4*len(clean[cat])
            records.extend(items)
            panels.append((cat,data,data['lab'][:,None]))
    with ThreadPoolExecutor(6) as pool:
        fields=np.stack(list(pool.map(describe,records)))
    assert fields.shape==(4476,72)
    assert np.array_equal(fields[:,:16],np.vstack([d['lab'] for _,d,_ in panels]))
    rows=experiment(order,panels,0,'base')
    modified=[]
    offset=0
    for cat,d,_ in panels:
        end=offset+len(d['lab'])
        modified.append((cat,d,fields[offset:end,None]))
        offset=end
    logs=[]
    for arm in ('pooled','center','multi'):
        def build(train):
            return factory(train,arm,logs)
        rows.extend(experiment(order,modified,0,arm,build))
    save(ROOT/'seam.csv',rows)
    save(ROOT/'seam-choices.csv',logs)


if __name__=='__main__':
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        main()
