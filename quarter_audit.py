"""Audit verification counts without dependence on any raw photographs."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import beta,binomtest
from record64 import compare

ROOT=Path('quarter_cache')
BASE=Path(__file__).parent


def audit():
    with (BASE/'quarter-lock.csv').open() as f:
        rules=list(csv.DictReader(f))
    with (ROOT/'quarter-validation.csv').open() as f:
        rows=list(csv.DictReader(f))
    for rule in rules:
        method=rule['method']
        panels=[]
        with np.load(ROOT/(method+'.npz')) as model:
            for j in range(3):
                blob=(ROOT/f'known-{method}-{j}.bin').read_bytes()
                assert len(blob)==1408
                with np.load(ROOT/f'known-queries-{j}.npz') as q:
                    scores=compare(model,blob,q)[0]
                    assert scores.shape==(144,22)
                raw=float(rule['cutoff'])
                gap=float(rule['gap'])
                winner=scores.argmax(1)
                first,second=np.sort(scores,axis=1)[:,[-1,-2]].T
                good=(first>=raw)&(first>second)&(first-second>=gap)
                same=winner[:44]==np.arange(44)//2
                hits=good[:44]&same
                wrong=scores>=raw
                wrong[np.arange(44),np.arange(44)//2]=False
                panels.append(dict(correct=hits.sum(),wrong_id=(good[:44]&~same).sum(),
                                   unknown=good[44:].sum(),false_pairs=wrong.sum(),
                                   both=hits.reshape(22,2).all(1).sum(),
                                   plus=hits[::2].sum(),minus=hits[1::2].sum()))
        for ix,kind in enumerate(['1','2','3','pooled']):
            r=next(row for row in rows if row['method']==method and row['panel']==kind)
            for k in panels[0]:
                observed=panels[ix][k] if ix<3 else sum(p[k] for p in panels)
                assert int(r[k])==observed
        hits,fa,pairs=map(int,[r['correct'],r['unknown'],r['false_pairs']])
        print(method,'passed',hits>=113 and fa<=2 and pairs<=93,
              'nominal known CI',binomtest(hits,132).proportion_ci(),
              'unknown one-sided upper',beta.ppf(.95,fa+1,300-fa))


if __name__=='__main__':
    audit()
