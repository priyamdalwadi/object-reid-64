"""Lock one conservative sensitivity analysis using only the original calibration chairs."""
import csv
import numpy as np
from quarter_final import BASE,ROOT,report,digest,compare,matrices,save,manifest_check


def run():
    manifest_check()
    records=list(csv.DictReader((BASE/'quarter-lock.csv').open()))
    r=records[0]
    assert r['method']=='log-base'
    path=ROOT/'log-base.npz'
    assert digest(path)==r['sha']
    with np.load(path) as model:
        maxima=[]
        for j in range(4):
            with np.load(ROOT/f'cal-queries-{j}.npz') as z:
                queries={k:z[k][:44] for k in z.files}
            panel=[]
            for k in range(4):
                if j==k:
                    continue
                blob=(ROOT/f'cal-log-base-{k}.bin').read_bytes()
                assert len(blob)==1408
                panel.append(compare(model,blob,queries)[0].max(1))
            maxima.extend(np.stack(panel).reshape(3,22,2).max((0,2)))
        assert len(maxima)==88
        cut=max(float(r['cutoff']),np.nextafter(max(maxima),np.inf))
        results=report(list(matrices(model,'log-base','cal')),cut,float(r['gap']))
    rows=[dict(arm=name,model=key,cutoff=t,gap=g) for name,key,t,g in [
        ('primary','log-base',r['cutoff'],r['gap']),
        ('conservative','log-base',cut,r['gap']),
        ('neural','neural512',records[1]['cutoff'],records[1]['gap'])]]
    save(ROOT/'transfer-lock.csv',rows)
    print('Conservative',cut,results)


if __name__=='__main__':
    run()
