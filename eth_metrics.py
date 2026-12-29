"""Fixed ETH-80 transfer, with query identities resampled at fixed enrollment."""
import numpy as np
from query_warp import ROOT, trials, audit, outcomes, save


def _bootstrap(names, per_id):
    # All entries for a query ID travel together, including both directions
    # and every wrong-pair comparison. Never resample the gallery columns.
    rng = np.random.default_rng(2026)
    draws = np.zeros((10000, 4), dtype=np.int64)
    for enrolled in (True, False):
        for label in sorted(set(names)):
            ids = np.flatnonzero((names == label) & ((np.arange(80) < 22) == enrolled))
            sampled = rng.choice(ids, (len(draws), len(ids)), replace=True)
            draws += per_id[sampled].sum(axis=1)
    metrics = ('correct', 'wrong', 'unknown', 'false_pairs')
    rows = []
    for j, (name, denom) in enumerate(zip(metrics, (44, 44, 116, 3476))):
        lo, hi = np.percentile(draws[:, j] / denom, [2.5, 97.5])
        count = int(per_id[:, j].sum())
        rows.append(dict(scope='first', metric=name, count=count, denominator=denom,
                         rate=count/denom, low95=lo, high95=hi, draws=len(draws), seed=2026))
    return rows


def report(scores, t, h, classes):
    """Rows alternate 90 and 270 degrees in gallery-column identity order."""
    scores = np.asarray(scores)
    names = np.asarray(classes)
    if scores.shape != (160, 80) or not np.isfinite(scores).all() or not np.isfinite([t, h]).all():
        raise ValueError('Expected a finite 160 by 80 score array and two finite gates')
    if (names.shape != (80,) or len(set(names)) != 8 or
            not np.array_equal(names, np.tile(sorted(set(names)), 10))):
        raise ValueError('Expected ten rounds of eight classes in alphabetical order')

    block = trials(scores, 80)
    hit, unknown, info = outcomes(block, t, h)
    z, _, _, _, _, accepted, right = info
    wrong = accepted[:, :44] & ~hit
    ids = (np.arange(80)[:, None] + np.arange(80)) % 80
    nonmate = np.arange(160)[:, None] // 2 != np.arange(22)
    fp = ((z >= t) & nonmate).sum(axis=2).reshape(80, 80, 2)
    hit = hit.reshape(80, 22, 2)
    wrong = wrong.reshape(80, 22, 2)
    unknown = unknown.reshape(80, 58, 2)
    right = right.reshape(80, 22, 2)
    same = np.repeat(names[ids], 2, axis=1)[:, :, None] == names[ids[:, :22]][:, None, :]
    within = same & nonmate
    assert np.all(within.sum(axis=(1, 2)) == 396)
    same_winner = np.take_along_axis(same, info[1][:, :, -1:], axis=2)[:, 44:, 0]
    unknown_flat = unknown.reshape(80, 116)
    per_id = np.zeros((80, 4), dtype=np.int64)
    per_id[:22, 0] = hit[0].sum(axis=1)
    per_id[:22, 1] = wrong[0].sum(axis=1)
    per_id[22:, 2] = unknown[0].sum(axis=1)
    per_id[:, 3] = fp[0].sum(axis=1)
    intervals = _bootstrap(names, per_id)
    totals, categories = [], []
    for scope, n in [('first', 1), ('all', 80)]:
        d = audit(block[:n], 'sum', t, h)
        assert (d['known'], d['absent'], d['pairs']) == (44*n, 116*n, 3476*n)
        passed = (100*d['correct'] >= 85*d['known'] and
                  100*d['unknown'] < d['absent'] and 100*d['false_pairs'] < d['pairs'])
        same_fp = ((z[:n] >= t) & within[:n]).sum()
        cross_fp = ((z[:n] >= t) & ~same[:n] & nonmate).sum()
        same_fa = (unknown_flat[:n] & same_winner[:n]).sum()
        cross_fa = (unknown_flat[:n] & ~same_winner[:n]).sum()
        assert same_fp + cross_fp == d['false_pairs'] and same_fa + cross_fa == d['unknown']
        totals.append(dict(scope=scope, t=t, h=h, **d,
                           same_fp=same_fp, same_pairs=396*n, cross_fp=cross_fp, cross_pairs=3080*n,
                           same_fa=same_fa, cross_fa=cross_fa,
                           both=hit[:n].all(axis=2).sum(), passes=int(passed)))
        for label in sorted(set(names)):
            use = names[ids[:n]] == label
            known, absent = use[:, :22], use[:, 22:]
            good = hit[:n][known]
            bad = unknown[:n][absent]
            categories.append(dict(scope=scope, category=label, known=good.size,
                                   rank=right[:n][known].sum(), correct=good.sum(),
                                   plus=good[:, 0].sum(), minus=good[:, 1].sum(),
                                   both=good.all(axis=1).sum(), wrong=wrong[:n][known].sum(),
                                   absent=bad.size, unknown=bad.sum(), positive=bad[:, 0].sum(),
                                   negative=bad[:, 1].sum(), either=bad.any(axis=1).sum(),
                                   pairs=21*good.size + 22*bad.size, false_pairs=fp[:n][use].sum()))
        for key in categories[-1]:
            if key not in ('scope', 'category'):
                assert sum(r[key] for r in categories[-8:]) == totals[-1][key], key
    save(ROOT/'eth-counts.csv', totals)
    save(ROOT/'eth-classes.csv', categories)
    save(ROOT/'eth-intervals.csv', intervals)
    return totals, categories, intervals
