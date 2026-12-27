"""Independent score-path and trial recount at frozen operating point."""
from itertools import combinations
from validate41 import NEW,T,ROOT,measurements,records,matcher,aloi,banks,csv,np
from height35 import components
from sat40 import err,interval

def run():
    x=measurements(np.load(ROOT/'cue41.npy'),'top')
    q,h,rec,blank,_=records(NEW,x)
    assert not blank.any()
    # Reconstruct separately using the original development path.
    count=0
    maxerr=0
    with open('validation41.csv') as f:
        rows={(int(r['group']),int(r['split']),int(r['angle'])):
              [int(r[k]) for k in ('correct','wrong','false_accept')] for r in csv.DictReader(f)}
    with open('validation41-pairs.csv') as f:
        pairs={(int(r['angle']),int(r['query']),int(r['other'])):
               [int(r[k]) for k in ('correct','direct_false','clean_n','clean_correct','clean_false')] for r in csv.DictReader(f)}
    refs=banks(True)
    ids=np.arange(60)
    # Compute in blocks for each group, and one extra block for the hard pairs.
    with open('screen41.csv') as f:
        hard=[NEW.index(int(r[key])) for r in csv.DictReader(f) for key in ('a','b')]
    results=[]
    for block in [ids[:20],ids[20:40],ids[40:],hard]:
        base=components([NEW[i] for i in block],np.zeros((20,72,3)),refs)[0]
        results.append(base-.5*err(x[block],interval(x[block])).sum(-1))
    for n,(angle,full) in enumerate(matcher(q,h,rec,x,blank)):
        for k in range(3):
            s=results[k][n]
            actual=full[:,k*20:k*20+20,k*20:k*20+20]
            maxerr=max(maxerr,float(np.max(abs(s-actual))))
            assert np.array_equal(s>=T,actual>=T)
            for j in range(5):
                pool=[(i+4*j)%20 for i in range(8,20)]
                counts=np.zeros(3,int)
                for a,b in combinations(pool,2):
                    u,v=s[:,pool,a],s[:,pool,b]
                    win=np.where((u>=T)&(u>v),a,np.where((v>=T)&(v>u),b,-1))
                    genuine=np.isin(pool,[a,b])
                    counts+=[(win==pool).sum(),((win>=0)&genuine&(win!=pool)).sum(),(win[:,~genuine]>=0).sum()]
                assert rows.pop((k,j,angle))==counts.tolist()
                count+=1
        clean=[start for start in range(72) if all((start+off)%72 for off in [0,4,10,14,angle//5])]
        for a in range(20):
            b=a^1
            s=results[3][n]
            correct=(s[:,a,a]>s[:,a,b])&(s[:,a,a]>=T)
            accepted=s[:,a,b]>=T
            assert pairs.pop((angle,NEW[hard[a]],NEW[hard[b]]))==[correct.sum(),accepted.sum(),len(clean),
                                                                 correct[clean].sum(),accepted[clean].sum()]
    assert not rows and not pairs and count==180
    print('Matched 180 group rows and 240 directed pair rows. Maximum group score difference',maxerr)

if __name__=='__main__':
    with aloi.threadpool_limits(1):run()
