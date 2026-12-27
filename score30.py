"""RGB development. The fixed 64-byte gallery stores one histogram per method."""
from transfer27 import ORDER,ANGLES,SPLITS,aloi,load,decisions,decode,csv,np
from diagnose28 import boundary,metrics
from rgb30 import cache

def features(ids):
    cols=[]
    for i in ids:
        with np.load(cache(i)) as f:
            cols.append([f[k] for k in ('x','y','h','blank','fallback')])
    return [np.stack(z) for z in zip(*cols)]

def banks(rgb,seed=2026):
    x,y=(features(ORDER[:60]) if rgb else load([0,1,2]))[:2]
    u,v=aloi.encode(x,y,seed)
    return [aloi.bank(seed),(u[:,::6],v[:,::6])]

def group(ids,refs,gray=None):
    x,y,h,blank,_=features(ids)
    if gray is not None:
        x,y,_,other=load([gray])
        blank|=other
    q,packed=aloi.encode(x,y)
    aux=np.rint(sum(np.roll(h,-j,axis=1) for j in [0,4,10,14])*(255/4)).astype('uint8')
    hist=[]
    for k in range(3):
        rec=np.concatenate((packed,aux[:,:,k]),-1)
        assert rec.dtype==np.uint8 and rec[0,0].nbytes==64
        z=rec[:,:,48:]
        hist.append(np.sqrt(z/z.sum(-1,keepdims=True)))
        g=decode(rec[:,:,:48])
    def near(a,c):
        return (a@c.reshape(-1,384).T).reshape(len(ids),72,len(c),12).max(-1).transpose(1,0,2)
    context=[(near(q,decode(v)),near(g,u)) for u,v in refs]
    rows=[]
    for d in ANGLES:
        def dot(a,c):
            return np.roll(a,-d//5,axis=1).transpose(1,0,2)@c.transpose(1,2,0)
        sem=dot(q,g)
        risk=[np.minimum(np.roll(a,-d//5,axis=0)[:,:,None],b[:,None]).max(-1) for a,b in context]
        colors=[(1-np.sqrt(np.maximum(0,1-dot(np.sqrt(h[:,:,k]),z)))).astype('f') for k,z in enumerate(hist)]
        assert all(np.isfinite(z).all() for z in (sem,*risk,*colors))
        sem[np.roll(blank,-d//5,axis=1).T]=-np.inf
        rows.append([sem,*risk,*colors])
    return np.stack(rows,1)

def scores(data,b,c,w):
    return ((1-w)*data[0]+w*data[3+c]-.3*data[1+b]).astype('d')

def summarize(s,t):
    r=np.array([[np.mean([(decisions(a,ids)[0]>=t).mean() for ids in SPLITS]) for a in group] for group in s])
    mean,wrong,far=metrics(s,t)
    ok=all([r[:,9].min()>=.85,r[:,:8].mean(1).min()>=.8875,r[:,0].min()>=.98,
            r[:,8].min()>=.512,r[:,10:].mean(1).min()>=.8123,far<.01,wrong<.01])
    return [mean,wrong,far,*r[:,9],r[:,:8].mean(1).min(),r[:,0].min(),r[:,8].min(),r[:,10:].mean(1).min(),ok]

def run():
    *_,blank,fallback=features(ORDER)
    print('Blank, fallback',blank.sum(),fallback.sum())
    with open('score30.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['rgb','bank','color','weight','threshold','mean','wrong','far','group5','group6','group7',
                      'min_prior','min_initial','min_probe90','min_near','pass'])
        for rgb in (False,True):
            refs=banks(rgb)
            data=np.stack([group(ORDER[i*20:i*20+20],refs,None if rgb else i) for i in range(3,8)],1)
            for b,name in enumerate(['COIL','ALOI']):
                for c,label in enumerate(['lab','rg','hue']):
                    for w in [.25,.4]:
                        s=scores(data,b,c,w)
                        t=boundary(s[:2],.009,False)
                        result=summarize(s[2:],t)
                        print(rgb,name,label,w,np.round(result[:3],4),result[-1],flush=True)
                        out.writerow([rgb,name,label,w,t,*result])

if __name__=='__main__':
    with aloi.threadpool_limits(1): run()
