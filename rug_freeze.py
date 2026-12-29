"""From CameraLab before any new acquisition. For replay use the pinned CSV."""
from spin_capacity import inventory
from family_pool import ROOT,sha,csv,cv2,ThreadPoolExecutor,fingerprint

OUT=ROOT/'rug-v1'
FRAMES=tuple(range(0,72,9))


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(path,sha(path.read_bytes()),len(rows),flush=True)


def mark(path):
    return dict(sha256=sha(path.read_bytes()),dhash=str(fingerprint(path)))


if __name__=='__main__':
    cv2.setNumThreads(1)
    families,valid,cats,seen=inventory(True)
    selected={}
    for group in families.values():
        if group&seen or not group&valid or set.union(*(cats[k] for k in group))!={'RUG'}:
            continue
        spin=min(group&valid,key=lambda k:sha(k.encode()))
        selected[spin]=sha(','.join(sorted(group)).encode())
    assert len(selected)==len(set(selected.values()))==145
    OUT.mkdir(exist_ok=True)
    rows=[dict(index=i,role='fit' if i<48 else 'cal' if i<88 else 'blind',spin=k,
               family=selected[k],frames=' '.join(map(str,FRAMES)))
          for i,k in enumerate(sorted(selected,key=lambda k:sha(('rug-v1/'+k).encode())))]
    write(OUT/'rug-roles.csv',rows)
    paths=sorted(p for p in ROOT.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    assert not any(OUT in p.parents for p in paths)
    with ThreadPoolExecutor(6) as workers:
        write(OUT/'earlier.csv',list(workers.map(mark,paths)))
