"""Retrospective diagnostic, run after kiss_metric."""
from kiss_metric import run,table,evaluate,save,ROOT,threadpool_limits
from risk_limits import check,pooled_test,test_raw,events,audit


def main():
    check()
    pooled_test()
    test_raw()
    prior=table('kiss-metric')
    data={}
    def collect(arm,group,cat,angle,z,t,h):
        for row in evaluate(z,t,h):
            ref,=[r for r in prior if r['arm']==arm and r['category']==cat and r['group']==group
                  and int(r['start'])==angle and r['scope']==row['scope']]
            assert float(ref['t'])==t and float(ref['h'])==h
            assert all(str(v)==ref[k] for k,v in row.items())
        data.setdefault((arm,group),[]).append(events(z,t,h))
    run(collect)
    assert len(data)==10 and sum(map(len,data.values()))==110
    rows=[audit(*k,d) for k,d in data.items()]
    for row in rows:
        if row['arm']=='base':
            prior_row,=[r for r in table('risk-limits') if r['arm']=='base' and r['group']==row['group']]
            assert all(str(v)==prior_row[k] for k,v in row.items())
    save(ROOT/'kiss-limits.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
