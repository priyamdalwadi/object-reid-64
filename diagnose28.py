"""Development-only score diagnostics on used ALOI groups."""
from transfer27 import load,aloi,ANGLES,SPLITS,decisions,ORDER,np,csv
from verify_common import decode
from normalized import ortho,norm

def cases(i):
    x,y,h,blank=load([i])
    assert not blank.any()
    q,packed=aloi.encode(x,y)
    u,v=aloi.bank()
    def neighbors(a,b):
        return (a@b.reshape(648,384).T).reshape(20,72,54,12).max(-1).transpose(1,0,2)
    r=neighbors(q,decode(v))
    def pool(a,late=False):
        return sum(w*np.roll(a,-k,axis=1) for w,k in zip([1,1,2,2] if late else [1]*4,[0,4,10,14]))
    z=np.rint(pool(h)*(255/4)).astype('uint8')
    z=np.sqrt(z/z.sum(-1,keepdims=True))
    proj=[x@ortho(384,256),y@ortho(768,128)]
    for name in ['packed','late','projected','full']:
        if name=='late':
            bits=np.concatenate([pool(a,True)>=0 for a in proj],-1)
            g=decode(np.packbits(bits,-1))
        else:
            g=decode(packed)
        b=neighbors(g,u)
        out=[]
        for d in ANGLES:
            def dot(a,c):
                return np.roll(a,-d//5,axis=1).transpose(1,0,2)@c.transpose(1,2,0)
            if name in ('packed','late'):
                score=.75*dot(q,g)
            else:
                features=proj if name=='projected' else [x,y]
                score=sum(w*dot(norm(a),norm(pool(a))) for w,a in zip([.5,.25],features))
            for j in (0,1):
                score+=.125*(1-np.sqrt(np.maximum(0,1-dot(np.sqrt(h[:,:,j]),z[:,:,j])))).astype('f')
            risk=np.minimum(np.roll(r,-d//5,axis=0)[:,:,None],b[:,None]).max(-1)
            out.append([score-.3*risk,score])
        for suffix,s in zip(['','-plain'],np.stack(out,1)):
            yield name+suffix,s.astype(float)

def boundary(s,rate,wrong):
    cutoff=-np.inf
    for group in s:
        for matrix in group:
            for ids in SPLITS:
                for x in decisions(matrix,ids)[1 if wrong else 2:]:
                    x=x.ravel()
                    k=int(np.ceil(rate*x.size))
                    cutoff=max(cutoff,np.partition(x,-k)[-k])
    return np.nextafter(cutoff,np.inf)

def metrics(s,t):
    recalls=[]
    wrong=far=0
    for group in s:
        for d,matrix in zip(ANGLES,group):
            for ids in SPLITS:
                good,bad,neg=decisions(matrix,ids)
                if d==160:
                    recalls.append((good>=t).mean())
                wrong=max(wrong,(bad>=t).mean())
                far=max(far,(neg>=t).mean())
    return [np.mean(recalls),wrong,far]

def run():
    sets=[dict(cases(i)) for i in range(3,8)]
    with open('diagnose28.csv','w',newline='') as a,open('pairs28.csv','w',newline='') as b:
        report=csv.writer(a)
        pairs=csv.writer(b)
        report.writerow(['method','threshold','recall','wrong','far','forced','posthoc','fixed_recall','fixed_wrong','fixed_far'])
        pairs.writerow(['method','query','candidate','above_threshold_of_72','missed_genuine_of_2376'])
        for name in sets[0]:
            scores=[x[name] for x in sets]
            test=scores[2:]
            t=boundary(scores[:2],.009,False)
            upper=boundary(test,.01,True)
            forced=[]
            for i,group in enumerate(test,5):
                ids=ORDER[i*20:i*20+20]
                s=group[9]
                for split in SPLITS:
                    forced.append(np.mean(decisions(s,split)[0]>-np.inf))
                for j,obj in enumerate(ids):
                    misses=0
                    for split in SPLITS:
                        if j not in split: continue
                        for k in split:
                            if k!=j:
                                misses+=np.sum((s[:,j,j]<t)|(s[:,j,j]<=s[:,j,k]))
                    for k,other in enumerate(ids):
                        hits=int(np.sum(s[:,j,k]>=t))
                        if hits or j==k:
                            pairs.writerow([name,obj,other,hits,misses if k==j else ''])
            row=[name,t,*metrics(test,t),np.mean(forced),metrics(test,upper)[0],
                 *(metrics(test,aloi.T) if name in ('packed','late') else ['']*3)]
            print(name,np.round(row[2:7],5),flush=True)
            report.writerow(row)

if __name__=='__main__':
    with aloi.threadpool_limits(1): run()
