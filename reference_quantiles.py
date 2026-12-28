from distribution_extract import profiles, groups, BASE, csv, CATS, cv2, np, ThreadPoolExecutor, ROOT

if __name__=='__main__':
    cv2.setNumThreads(1)
    old={}
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite']:
        for r in csv.DictReader((BASE/(name+'.csv')).open()):
            old[r['spin'],int(r['degrees'])]=r
    refs=[[old[k,i] for k in g[-12:] for i in (0,90,180,270)] for g in groups()]
    new=list(csv.DictReader((BASE/'final-eligible.csv').open()))
    for c in CATS:
        refs.append([r for r in new if r['category']==c and r['role']=='ref'])
    assert len(refs)==10
    with ThreadPoolExecutor(6) as pool:
        out=[]
        for rows in refs:
            assert len(rows)==48 and len({r['spin'] for r in rows})==12
            assert all(int(r['degrees'])==i%4*90 for i,r in enumerate(rows))
            out.append(np.stack(list(pool.map(profiles,rows))))
    print('Missing profiles',int((np.stack(out)[:,:,0]==0).sum()))
    np.save(ROOT/'reference-quantiles.npy',np.stack(out))
