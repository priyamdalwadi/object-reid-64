"""Retrospective 22-record experiments. Run from CameraLab."""
from reference import support, affine
from center import (read, panel, subset, pack, center, compare, project, CATS,
                    np, save, ROOT, threadpool_limits, measurements, result,
                    gates, floor_for)
from final_eligible import CATS as NEW
from quarter_final import digest, BASE
import csv
import json


def galleries():
    old = read('opposite')
    for i, category in enumerate(CATS):
        d = panel(old, i, 122)
        refs = subset(d, slice(440, None))
        m = center(subset(refs, slice(0, None, 4)), .5)
        blob = pack(m, subset(d, slice(88)), 2)
        j = np.arange(22, 110)
        q = subset(d, np.r_[np.arange(1, 88, 2), 4*j+1+2*(j%2)])
        yield category, refs, blob, q
    data = read('final-images')
    pos = 0
    for cat, n in NEW.items():
        refs = subset(data, slice(pos+88+n, pos+136+n))
        pos += 136+n
        yield cat, refs, (ROOT/(cat+'.bin')).read_bytes(), read(cat+'-probes')


def scores(refs, blob, q, head):
    m = center(subset(refs, slice(0, None, 4)), .5)
    u, v = affine(support(refs), head, 'mad')
    bank = pack(m, refs, 2)
    sides = subset(refs, slice(1, None, 2))
    assert len(blob) == 1408 and len(bank) == 768
    def sim(g, probes):
        return project(compare(m, g, probes)[1], head)
    s = sim(blob, q)
    a = sim(bank, q)
    b = sim(blob, sides)
    a0, b0 = a.mean(1, keepdims=True), b.mean(0)
    qa = (s-a0)/np.maximum(1, a.std(1, keepdims=True))
    gb = (s-b0)/np.maximum(1, b.std(0))
    memory = len(bank)+sum(x.nbytes for x in sides.values())
    return dict(raw=s, mad=(s-u)/v, query=qa, candidate=gb, symmetric=(qa+gb)/2,
                subtract=s-(a0+b0)/2), memory


def bound(mats, h):
    (a,b,_,hit),(u,v,_,_),p = measurements(mats)
    low = floor_for(p, len(p))
    best = 0
    for t in np.unique(a[hit & (a >= low)]):
        eligible = (u >= t) & (v > 0)
        g = floor_for((u+h*v)[eligible], len(u))
        r = result(mats,h,t,g)
        assert 100*r['unknown'] < r['absent'] and 100*r['false_pairs'] < r['pairs']
        best = max(best,r['correct'])
    return best


def run():
    lock = next(csv.DictReader((BASE/'final-lock.csv').open()))
    assert digest(ROOT/'final-fit.npz') == lock['sha']
    assert digest(ROOT/'log-base.npz') == lock['base']
    for name,value in json.loads((BASE/'final-hashes.json').read_text()).items():
        assert digest(ROOT/name) == value
    head = read('final-fit')
    by_cat = {}
    for cat,refs,blob,q in galleries():
        variants, cost = scores(refs,blob,q,head)
        by_cat.setdefault(cat,[]).append(variants)
    print('Shared reference bytes per domain',cost)
    rows = []
    for method in variants:
        panels = {c:[(v[method][:44],v[method][44:]) for v in vs] for c,vs in by_cat.items()}
        prev = sum([panels[c] for c in NEW],[])
        if method == 'mad':
            check = result(prev,.5,float(lock['raw']),float(lock['winner']))
            old = list(csv.DictReader((BASE/'final-results.csv').open()))[-1]
            assert all(check[k] == int(old[k]) for k in check)
        for h in (0,.5):
            totals = {}
            for c,ev in panels.items():
                t,g = gates(sum([z for k,z in panels.items() if k!=c],[]),h)
                r = result(ev,h,t,g)
                rows.append(dict(method=method,h=h,category=c,t=t,g=g,ceiling='',**r))
                totals.setdefault('prior_test' if c in NEW else 'fit',[]).append(r)
            for label,parts in totals.items():
                agg = {k:sum(a[k] for a in parts) for k in r}
                ceiling = bound(prev,h) if label=='prior_test' else ''
                rows.append(dict(method=method,h=h,category=label,t='',g='',ceiling=ceiling,**agg))
                if label=='prior_test':
                    print(method,h,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'],ceiling)
    save(ROOT/'cohort.csv',rows)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
