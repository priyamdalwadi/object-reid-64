"""From CameraLab after rug_freeze. Only integrity checks, no recognition."""
from rug_freeze import OUT,FRAMES,write,mark
from family_pool import ROOT,BASE,sha,csv,cv2,ThreadPoolExecutor,Counter
import requests,time,io,numpy as np


def pinned(path,digest):
    b=path.read_bytes().replace(b'\r\n',b'\n')
    assert sha(b)==digest
    return list(csv.DictReader(io.StringIO(b.decode())))


def fetch(key):
    spin,i=key
    name=f'{spin}_{i:02d}.jpg'
    path=OUT/name
    url=f'https://amazon-berkeley-objects.s3.amazonaws.com/spins/original/{spin[:2]}/{spin}/{name}'
    if not path.exists():
        for attempt in range(4):
            try:
                r=requests.get(url,timeout=30)
                if r.status_code==404:
                    return dict(status='missing')
                r.raise_for_status()
                data=r.content
                if cv2.imdecode(np.frombuffer(data,np.uint8),1) is None:
                    if attempt==3:
                        return dict(status='decode')
                    continue
                path.write_bytes(data)
                break
            except requests.RequestException:
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    assert cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),1) is not None
    return dict(status='ok',file=path.relative_to(ROOT).as_posix(),url=url,**mark(path))


if __name__=='__main__':
    cv2.setNumThreads(1)
    roles=pinned(BASE/'rug-roles.csv','f4ef17acc57aa3c6dd684000b34c0cc9751d182302fcccee6e0641ae241ee217')
    prev=pinned(OUT/'earlier.csv','26839dcc3fb0a6796b0e17e12f2bbe3bcd439cc4f1822885835d4f9d34b487ff')
    known={r['sha256'] for r in prev}
    marks=[int(r['dhash']) for r in prev]
    assert len(roles)==len(set(r['family'] for r in roles))==145 and len(prev)==15400
    records,details=[],[]
    with ThreadPoolExecutor(8) as workers:
        for row in roles:
            assert tuple(map(int,row['frames'].split()))==FRAMES
            images=list(workers.map(fetch,[(row['spin'],i) for i in FRAMES]))
            files=[r for r in images if r['status']=='ok']
            hashes={r['sha256'] for r in files}
            current=[int(r['dhash']) for r in files]
            near=any((a^b).bit_count()<=4 for a in current for b in marks)
            status='incomplete' if len(files)<8 else 'exact' if hashes&known else 'keep'
            details.append(dict(row,status=status,near=int(near),repeated=len(files)-len(hashes),
                                missing=sum(r['status']=='missing' for r in images),
                                decode=sum(r['status']=='decode' for r in images)))
            if status=='keep':
                known.update(hashes)
                marks.extend(current)
                for i,r in zip(FRAMES,images):
                    records.append(dict(role=row['role'],spin=row['spin'],degrees=i*5,near=int(near),
                                        file=r['file'],sha256=r['sha256'],url=r['url']))
            if len(details)%10==0:
                print(len(details),flush=True)
    print(Counter((r['role'],r['status'],r['near']) for r in details))
    write(OUT/'rug-eligibility.csv',details)
    write(OUT/'rug-manifest.csv',records)
