"""Check archived counts from the repository with Python and pandas."""
import pandas as pd

data=pd.read_csv('sig-budget.csv')
keys=['scope','category','fold','start','arm']
assert len(data)==960 and not data.duplicated(keys+['thin']).any()
fields=['known','absent','pairs','false_pairs','correct','unknown','wrong','rank','eligible',
        'gained','lost','added','prevented','rank_gain','rank_loss']
totals=data[data.thin==-1].set_index(keys)[fields].sort_index()
parts=data[data.thin!=-1].groupby(keys)[fields].sum().sort_index()
pd.testing.assert_frame_equal(totals,parts)
assert (data.correct<=data.eligible).all() and (data.eligible<=data['rank']).all()
assert (data.pairs==21*data.known+22*data.absent).all()
for thin in [-1,0,1,2,3]:
    group=data[data.thin==thin].set_index(keys).sort_index()
    base=group.xs('original',level='arm')
    for arm in ['extra','pad']:
        v=group.xs(arm,level='arm')
        assert (v.correct-base.correct==v.gained-v.lost).all()
        assert (v.unknown-base.unknown==v.added-v.prevented).all()
        assert (v['rank']-base['rank']==v.rank_gain-v.rank_loss).all()
        assert (v.known==base.known).all() and (v.absent==base.absent).all()
pooled=totals.groupby(['scope','arm']).sum()
for scope,counts in [('first',[1408,1688,66704]),('all',[68112,91672,3447136])]:
    assert (pooled.loc[scope,['known','absent','pairs']].values==counts).all()
print(pooled.to_string())
print(totals.loc['all'].groupby(['category','arm']).sum()[['correct','rank','unknown','false_pairs']])
print(data[(data.category=='PILLOW')&(data.scope=='all')].groupby(['thin','arm'])[
    ['known','rank','eligible','correct','absent','unknown']].sum())
