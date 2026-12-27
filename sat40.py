from hard38 import IDS,IDX,ROOT,aloi,banks,packed,features,decode,np,csv,pairs,ANGLES
from height35 import components
from mix31 import report,boundary
from validate32 import T
from cue39 import names

def measurements(x,key):
    top=x[:,:,names.index('s0')]
    other=(top+x[:,:,names.index('s1')])/2 if key=='quarter' else x[:,:,names.index(key)]
    if key in ('height','top'):other=other/144
    return np.stack([top,other],axis=-1)

def interval(x):
    v=x[:,IDX]
    code=np.rint(np.concatenate([v.min(2),v.max(2)],-1)*255).astype('uint8')
    assert code[0,0].nbytes==4
    return code

def err(x,code):
    a=np.stack([np.roll(x,-d//5,axis=1).transpose(1,0,2) for d in ANGLES])[:,:,:,None]
    b=code.transpose(1,0,2)[None,:,None]/255
    return abs(a-np.clip(a,b[...,:2],b[...,2:]))

def calibrate(s):
    from transfer27 import SPLITS,decisions
    n=np.stack([decisions(m,ids)[2] for g in s for m in g for ids in SPLITS])
    cuts=[]
    for r in [.009,.005,.0025,.001]:
        k=int(np.ceil(47520*r))
        cuts.append(np.nextafter(np.partition(n,-k,axis=1)[:,-k].max(),np.inf))
    return cuts+[T]

def assess(name,s,w):
    cuts=calibrate(s[:2])
    good=[]
    for t,row in zip(cuts,report(s[2:],cuts)):
        p=pairs(s[6],t)
        passed=row[-1] and p[0]+p[1]==0 and p[2]>=.85
        w.writerow([*name,t,*row,*p,passed])
        if passed:good.append(row[1])
    if good:print(name,good,flush=True)

def baseline():
    refs=banks(True)
    return np.stack([components(IDS[i:i+20],np.zeros((20,72,3)),refs)[0] for i in range(60,220,20)])

def run():
    x=np.load(ROOT/'cue39.npy')
    base=baseline()
    with open('sat40.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['cue','quantile','aggregation','weight','threshold','mean','minimum','wrong','far','old_pass','a','b','bear_recall','c','d','second_recall','pass'])
        assess(['base',0,'max',0],base,w)
        for key in ['sat','s7','quarter','height','top']:
            v=measurements(x,key)
            c=interval(v)
            e=np.stack([err(v[i:i+20],c[i:i+20]) for i in range(0,220,20)])
            train=e[:3,9,:,np.arange(20),np.arange(20)]
            for q in [0,.8,.95]:
                tol=np.quantile(train.reshape(-1,2),q,axis=0) if q else 0
                dist=np.maximum(0,e[3:]-tol)
                for agg,a in [('max',.5),('max',1),('sum',.5)]:
                    penalty=dist.max(-1) if agg=='max' else dist.sum(-1)
                    assess([key,q,agg,a],base-a*penalty,w)
            print('Finished',key,flush=True)
if __name__=='__main__':
    with aloi.threadpool_limits(1):run()
