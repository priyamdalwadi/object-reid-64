"""Run from CameraLab to collect only fitting and calibration obliques."""
from quarter_pool import download,cf,csv,cv2
from look_data import split,groups
import os,sys

if __name__=='__main__':
    order,_,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    ids=sum(groups(),[])
    jobs=[(ids[k],j) for ix in [order[:,:40],order[:,40:80]] for k in ix.ravel() for j in (9,27,45,63)]
    assert len(set(jobs))==len(jobs)==1920
    os.chdir('abo')
    if '--probe' in sys.argv:
        result=download(jobs[0])
        print(result)
        sys.exit(0 if result else 1)
    cv2.setNumThreads(1)
    with cf.ThreadPoolExecutor(8) as pool,open('pose-fold-manifest.csv','w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['spin','degrees','file','sha256','url'])
        count=0
        for j,r in enumerate(pool.map(download,jobs)):
            if r:
                writer.writerow(r)
                count+=1
            if j%250==0:
                print(j,count,flush=True)
    print(count,'of',len(jobs))
    assert count==len(jobs)
