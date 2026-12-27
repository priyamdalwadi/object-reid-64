from score30 import ORDER,ANGLES,aloi,load,decisions,csv,np,banks,group,SPLITS
from diagnose28 import boundary

def thresholds(cal):
    negatives=np.stack([decisions(m,ids)[2] for g in cal for m in g for ids in SPLITS])
    for rate in [.009,.005,.0025]:
        k=int(np.ceil(rate*47520))
        v=np.partition(negatives,-k,axis=1)[:,-k].max()
        yield str(rate),np.nextafter(v,np.inf)
    yield 'pooled',np.quantile(negatives,.997)

def gray(i):
    h=load([i])[2]
    z=np.rint(sum(np.roll(h,-j,axis=1) for j in [0,4,10,14])*(255/4)).astype('uint8')
    z=np.sqrt(z/z.sum(-1,keepdims=True))
    def dot(a,c,d):
        return np.roll(a,-d//5,axis=1).transpose(1,0,2)@c.transpose(1,2,0)
    return np.stack([.5*sum((1-np.sqrt(np.maximum(0,1-dot(np.sqrt(h[:,:,j]),z[:,:,j],d)))).astype('f')
                            for j in (0,1)) for d in ANGLES])

def mix(data,alpha,col):
    return (.75*data[0]+.25*data[col]-.3*((1-alpha)*data[1]+alpha*data[2])).astype(float)

def report(s,cuts):
    counts=np.zeros((len(cuts),len(s),12,5,3),dtype=int)
    for i,g in enumerate(s):
        for j,a in enumerate(g):
            for k,ids in enumerate(SPLITS):
                xs=decisions(a,ids)
                for l,t in enumerate(cuts):
                    counts[l,i,j,k]=[np.sum(x>=t) for x in xs]
    for vals in counts:
        r=vals[:,:,:,0].mean(2)/9504
        wrong=vals[:,:,:,1].max()/9504
        far=vals[:,:,:,2].max()/47520
        ok=all([r[:,9].min()>=.85,r[:,:8].mean(1).min()>=.8875,r[:,0].min()>=.98,
                r[:,8].min()>=.512,r[:,10:].mean(1).min()>=.8123,far<.01,wrong<.01])
        yield [r[:,9].mean(),r[:,9].min(),wrong,far,ok]

def run():
    refs=banks(True)
    data=np.stack([group(ORDER[i*20:i*20+20],refs) for i in range(3,8)],1)
    data=np.concatenate([data,np.stack([gray(i) for i in range(3,8)])[None]])
    with open('mix31.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['alpha','color','cal','threshold','mean','minimum','wrong','far','pass','posthoc','posthoc_min'])
        for j,color in enumerate(['lab','rg','hue','gray']):
            for a in [0,1/3,.5,2/3,1]:
                s=mix(data,a,3+j)
                rules=list(thresholds(s[:2]))
                upper=boundary(s[2:],.01,True)
                *rows,diagnostic=report(s[2:],[t for _,t in rules]+[upper])
                print(color,a,round(diagnostic[1],4),[label for (label,_),row in zip(rules,rows) if row[-1]],flush=True)
                for (label,t),row in zip(rules,rows):
                    w.writerow([a,color,label,t,*row,*diagnostic[:2]])

if __name__=='__main__':
    with aloi.threadpool_limits(1): run()
