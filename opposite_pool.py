from pathlib import Path
import csv
from quarter_pool import download,cf

BASE=Path(__file__).parent


def groups():
    def manifest(name):
        return list(csv.DictReader((BASE/(name+'.csv')).open()))[::3]
    chairs=manifest('quarter-known')+manifest('quarter-absent')
    others=manifest('transfer-sample')
    for j in range(3):
        yield [r['spin'] for r in chairs if int(r['panel'])==j]
    for c in ['TABLE','SOFA','LAMP']:
        yield [r['spin'] for r in others if r['category']==c]


if __name__=='__main__':
    jobs=[(k,36) for group in groups() for k in group]
    assert len(set(jobs))==len(jobs)==732
    with cf.ThreadPoolExecutor(10) as pool, open('opposite.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['spin','degrees','file','sha256','url'])
        for i,result in enumerate(pool.map(download,jobs)):
            if result:
                w.writerow(result)
            else:
                print('failed',jobs[i])
            if i%100==0:
                print(i,flush=True)
