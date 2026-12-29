"""Whole-object surface alternatives using existing ABO development inputs."""
from fixed_transfer import (coverage,split,groups,read,subset,encoder,panel_fit,StandardScaler,
                            table,datasets,scores,evaluate,np,save,ROOT,threadpool_limits)
from gate_limit import limit
from distribution_extract import cv2,crop,Path,ThreadPoolExecutor,profiles


def describe(r):
    rgb,_,bands,fallback=crop(cv2.imread(str(Path('abo')/r['file'])))
    im=rgb.copy()
    mask=cv2.erode((im.min(2)<235).astype('u1'),np.ones((5,5),'u1'),
                   borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    assert mask.sum()>=8
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    l,a,b=cv2.cvtColor(im,cv2.COLOR_RGB2Lab)[mask].astype('f').T
    grad=np.hypot(cv2.Sobel(gray,-1,1,0)[mask],cv2.Sobel(gray,-1,0,1)[mask])/4
    lap=abs(cv2.Laplacian(gray,cv2.CV_32F)[mask])
    def quant(*args):
        return np.quantile(np.stack(args),[.125,.375,.625,.875],axis=1)
    dist=quant(l,2*np.hypot(a-128,b-128),48*np.log1p(lap),48*np.log1p(grad))
    color=quant(l,128+3*(a-128),128+3*(b-128),48*np.log1p(grad))
    count=np.zeros(gray.shape,'u1')
    for dy in (-2,0,2):
        for dx in (-2,0,2):
            if dy or dx:
                count+=np.roll(gray,(dy,dx),axis=(0,1))-gray>3
    p=np.bincount(count[mask],minlength=9)/mask.sum()
    local=color.copy()
    local[:,3]=254*np.array([p[0],p[1:3].sum(),p[3:6].sum(),p[6:8].sum()])
    raw=np.rint(np.stack([dist,color,local]))
    clipped=((raw<0)|(raw>254)).sum(axis=(1,2))
    chroma=raw[1,:,1:3]
    stats=[fallback,p[8],((chroma<0)|(chroma>254)).sum(),*clipped]
    return np.vstack([bands,(raw.clip(0,254)+1).astype('u1').reshape(3,16)]),stats


def load():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    index={(r['spin'],int(r['degrees'])):r for name in
           ['quarter-known','quarter-absent','transfer-sample','opposite'] for r in table(name)}
    manifest=[index[k,j] for g in groups() for k in g for j in (0,90,180,270)]
    panels=[('original',old,manifest,None)]
    for i,cat,_,data,dist in datasets():
        if i>=6:
            rows=[r for r in table('final-eligible') if r['category']==cat and r['role']!='ref']
            assert len(rows)==4*len(clean[cat])==len(data['lab'])
            panels.append((cat,data,rows,dist))
    output=[]
    logs=[]
    with ThreadPoolExecutor(6) as pool:
        for cat,data,rows,dist in panels:
            results=list(pool.map(describe,rows))
            fields=np.stack([v for v,_ in results])
            stats=np.array([v for _,v in results])
            assert np.array_equal(fields[:,0],data['lab'])
            if dist is not None:
                assert np.array_equal(fields[:,1],dist)
            for j in [0,len(rows)//2,len(rows)-1]:
                assert np.array_equal(fields[j,1],profiles(rows[j]))
            assert fields[:,1:].min()>0
            logs.append(dict(panel=cat,images=len(rows),fallback=int(stats[:,0].sum()),
                        eight_mean=stats[:,1].mean(),chroma_clip=int(stats[:,2].sum()),
                        **{k:int(stats[:,3+j].sum()) for j,k in enumerate(['dist','color','local'])}))
            output.append((cat,data,fields))
            print(logs[-1],flush=True)
    save(ROOT/'surface-check.csv',logs)
    return order,output


def experiment(order,panels,j,arm,factory=encoder):
    _,data,fields=panels[0]
    old=dict(data,lab=fields[:,j].copy())
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    inputs=factory(train)
    x=inputs(train)
    scale=StandardScaler().fit(x.reshape(-1,15))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    w,_=panel_fit(design(x),'smooth',np.arange(6))
    def predict(d):
        return design(inputs(d))@w
    group=[scores(predict(fetch(ix[40:80])),0) for ix in order]
    p=np.concatenate([s[m] for s,m,*_ in group])
    h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in group),np.inf)
    t=np.nextafter(np.sort(p)[-824],np.inf)
    assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
    rows=[]
    def run(group,cat,d):
        z=predict(d)
        block=scores(z,0)
        for n,row in zip([1,len(block[0])],evaluate(z,t,h)):
            result=dict(group=group,category=cat,arm=arm,t=t,h=h,**row,**limit(block,n,row))
            if j==0 and factory is encoder:
                ref,=[r for r in table('gate-limit') if r['category']==cat and r['scope']==row['scope']]
                assert all(str(result[k])==ref[k] for k in ref)
                base,=[r for r in table('fixed-transfer') if r['category']==cat and
                       r['scope']==row['scope'] and r['arm']=='smooth' and r['group']==group]
                assert float(base['t'])==t and float(base['h'])==h
            rows.append(result)
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        run('original',cat,fetch(order[i,80:]))
    for cat,d,f in panels[1:]:
        run('extra',cat,dict(d,lab=f[:,j].copy()))
    assert len(rows)==20
    return rows


if __name__=='__main__':
    cv2.setNumThreads(1)
    with threadpool_limits(1):
        order,panels=load()
        rows=[]
        for j,arm in enumerate(['bands','dist','color','local']):
            rows.extend(experiment(order,panels,j,arm))
        save(ROOT/'surface.csv',rows)
