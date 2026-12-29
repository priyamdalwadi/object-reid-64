"""Run from CameraLab/abo to complete oblique views on fixed development spins."""
from quarter_pool import download,cf,csv,Path,cv2
import sys

if __name__=='__main__':
    source=Path(__file__).with_name('final-eligible.csv')
    ids=[r['spin'] for r in csv.DictReader(source.open()) if r['role']!='ref' and r['degrees']=='0']
    assert len(set(ids))==len(ids)==387
    jobs=[(k,i) for k in ids for i in (9,27,45,63)]
    if '--probe' in sys.argv:
        print(download(jobs[0]))
        sys.exit(0 if (Path('reserve')/(ids[0]+'_09.jpg')).exists() else 1)
    cv2.setNumThreads(1)
    with cf.ThreadPoolExecutor(8) as pool,open('azimuth-manifest.csv','w',newline='') as f:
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
