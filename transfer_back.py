from quarter_pool import download,cf,sha,csv

if __name__=='__main__':
    keys=sorted({r['spin'] for r in csv.DictReader(open('quarter-cal.csv'))},key=sha)[-12:]
    with cf.ThreadPoolExecutor(6) as pool, open('transfer-back.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['spin','degrees','file','sha256','url'])
        for row in pool.map(download,[(k,36) for k in keys]):
            assert row
            w.writerow(row)
