"""Check aggregate results from the GitHub checkout."""
import pandas as pd
import numpy as np

d=pd.read_csv('face-bank.csv')
k=['scope','category','fold','start','arm']
assert len(d)==576 and not d.duplicated(k+['agreement']).any()
cols=['known','correct','rank','wrong','eligible','unknown','absent','pairs','false_pairs']
tot=d[d.agreement=='all'].set_index(k).sort_index()
pd.testing.assert_frame_equal(tot[cols],d[d.agreement!='all'].groupby(k)[cols].sum().sort_index())
assert (d.pairs==d.known*21+d.absent*22).all()
assert (d.correct<=d.eligible).all() and (d.eligible<=d['rank']).all()
v=d.set_index(k+['agreement']).sort_index()
for x,y in [('unit','base'),('separate','base'),('separate','unit')]:
    a,b=[v.xs(name,level='arm') for name in (x,y)]
    assert (a.known==b.known).all() and (a.absent==b.absent).all()
    assert (a.correct-b.correct==a[y+'_gain']-a[y+'_loss']).all()
    assert (a.unknown-b.unknown==a[y+'_added']-a[y+'_prevented']).all()
pooled=tot.groupby(['scope','arm'])[cols].sum()
for scope,counts in [('first',[1408,1688,66704]),('all',[68112,91672,3447136])]:
    assert (pooled.loc[scope,['known','absent','pairs']].values==counts).all()
print(pooled.to_string())
print(tot.loc['all'].groupby(['category','arm'])[['correct','rank','unknown','false_pairs']].sum())
print(d[d.scope=='all'].groupby(['agreement','arm'])[['known','correct','absent','unknown','unit_gain','unit_loss',
    'unit_added','unit_prevented']].sum().to_string())
a=pd.read_csv('face-bank-stats.csv')
assert len(a)==16 and np.isfinite(a.min_norm).all() and a.min_norm.min()>1e-6
for arm,r in a.groupby('arm'):
    print(arm,r.records.sum(),r.dino_flips.sum()/(184*r.records.sum()),
          r.sig_flips.sum()/(128*r.records.sum()),r.seconds.sum()*1000/r.timed_records.sum(),
          r.min_norm.min(),r.dino_self.mean(),r.sig_self.mean())
print(pd.read_csv('face-bank-bounds.csv').query("category=='pooled'").to_string(index=False))
