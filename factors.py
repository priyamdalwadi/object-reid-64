from uncertainty import (enroll,compare,profiles,fit_scores,simulate,report,
                         np,BASE,ROOT,save,csv,threadpool_limits,subset,datasets)


def adjust(raw,blob,i,j):
    r=np.frombuffer(blob,'u1').reshape(-1,64)
    cos=(r[:,56:58].astype(float)-128)/127
    dev=r[:,58:].astype(float)-1
    scale=np.sqrt((1+cos)/2).clip(.5)
    factor=[1,np.sqrt(scale),scale][i]
    neural=(raw[:,:,:2]/factor).clip(-1,1)
    delta=np.rint(np.expm1(raw[:,:,2:])*4)/4
    return np.dstack([neural,np.log1p((delta-.25*j*dev).clip(0))])


def run():
    prior={(r['mode'],int(r['panel']),int(r['shift'])):r
           for r in csv.DictReader((BASE/'uncertainty-shifts.csv').open())}
    cache=np.load(ROOT/'signed.npz')
    bank=[]
    for k,c,ref,d,z in datasets():
        p=profiles(z,cache['arr_'+str(k)])
        m,blob,pad=enroll(ref,subset(d,slice(0,None,2)),p[::2])
        q=subset(d,slice(1,None,2))
        x=compare(m,pad,q,p[1::2],'control')
        assert np.array_equal(adjust(x,blob,0,0),x)
        assert np.array_equal(adjust(x,blob,2,2),compare(m,blob,q,p[1::2],'compensate'))
        bank.append((k,c,x,blob))
    summary=[]
    detail=[]
    worst=[]
    for i in range(3):
        for j in range(3):
            mode=f'N{i}P{j}'
            panels=[(k,c,adjust(x,blob,i,j)) for k,c,x,blob in bank]
            group=[]
            for k,c,s,t,h in fit_scores(panels):
                rr,_,_=simulate(s,k,c,t,h)
                if i==j and i!=1:
                    for r in rr:
                        old=prior['control' if i==0 else 'compensate',k,r['shift']]
                        assert all(r[a]==int(old[a]) for a in list(r)[3:])
                group.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
            counts=report(group)
            if mode=='N0P0':
                base=[r.copy() for r in counts]
            for r,b in zip(counts,base):
                assert r['panel']==b['panel'] and r['scope']==b['scope']
                for key in ['correct','rank','unknown','false_pairs']:
                    r['change_'+key]=r[key]-b[key]
            summary.extend(counts)
            for k,c,x in panels:
                truth=np.eye(x.shape[1],dtype=bool).repeat(2,0)
                for label,sel in [('mate',truth),('wrong',~truth)]:
                    a=x[sel]
                    detail.append(dict(mode=mode,panel=k,category=c,pair=label,n=len(a),
                                       saturation=(abs(a[:,:2])>=1).mean(),zero=(a[:,2:]==0).mean()))
            rates={}
            for c in sorted({r['category'] for r in group}):
                part=[r for r in counts if r['category']==c and r['scope']=='all']
                rates[c]=[sum(r[key] for r in part)/sum(r[den] for r in part) for key,den in
                          [('correct','known'),('rank','known'),('unknown','absent'),('false_pairs','pairs')]]
            if mode=='N0P0':
                ref_rates=rates
            w=dict(mode=mode)
            for ix,key in enumerate(['hit','rank','unknown','pair']):
                bad=(min if ix<2 else max)(rates,key=lambda c:rates[c][ix])
                w[key+'_category']=bad
                w[key]=rates[bad][ix]
                w[key+'_macro']=np.mean([a[ix] for a in rates.values()])
                if ix<2:
                    w[key+'_min_change']=min(rates[c][ix]-ref_rates[c][ix] for c in rates)
            worst.append(w)
    for name,data in [('summary',summary),('saturation',detail),('worst',worst)]:
        save(ROOT/('factor-'+name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
