"""Locked ALOI counts and first-gallery, fixed-gallery identity bootstrap."""
import numpy as np
from query_warp import ROOT, trials, audit, outcomes, save


_DRAWS = 10_000
_SEED = 2026
_LIMITS = {'first': (113, 7, 183), 'all': (15708, 991, 25687)}


def _panel(block, t, h, scope, rng):
    counts = audit(block, 'sum', t, h)
    hit, unknown, info = outcomes(block, t, h)
    z, _, _, _, _, accepted, _ = info
    wrong = accepted[:, :44] & ~hit
    # Each known probe has 21 negative opportunities, each absent probe 22.
    nonmate = np.arange(280)[:, None] // 2 != np.arange(22)
    false = ((z >= t) & nonmate).sum(axis=2)
    counts.update(wrong_plus=wrong[:, ::2].sum(), wrong_minus=wrong[:, 1::2].sum(),
                  false_pairs_plus=false[:, ::2].sum(), false_pairs_minus=false[:, 1::2].sum(),
                  both=hit.reshape(-1, 2).all(axis=1).sum(),
                  never=(~hit.reshape(-1, 2).any(axis=1)).sum())
    assert (hit.sum(), wrong.sum(), unknown.sum(), false.sum()) == tuple(
        counts[k] for k in ('correct', 'wrong', 'unknown', 'false_pairs'))
    assert (counts['known'], counts['absent'], counts['pairs']) == (
        44 * len(block), 236 * len(block), 6116 * len(block))
    if scope != 'first':
        return counts, None

    # Resample each ID's two probes and all their wrong-pair outcomes together.
    # Gallery columns and the frozen panel gates never change across draws.
    def draw(n, *arrays):
        idx = rng.integers(0, n, size=(_DRAWS, n))
        return [a.reshape(n, 2).sum(axis=1)[idx].sum(axis=1) for a in arrays]

    correct, misid, known_fp = draw(22, hit, wrong, false[:, :44])
    fa, unknown_fp = draw(118, unknown, false[:, 44:])
    return counts, dict(correct=correct, wrong=misid, unknown=fa, false_pairs=known_fp+unknown_fp)


def _intervals(panel, counts, draws):
    for metric, denominator in [('correct', 'known'), ('wrong', 'known'),
                                ('unknown', 'absent'), ('false_pairs', 'pairs')]:
        n = counts[denominator]
        low, high = np.percentile(draws[metric] / n, [2.5, 97.5])
        yield dict(panel=panel, scope='first', metric=metric, count=counts[metric],
                   denominator=n, rate=counts[metric]/n, low95=low, high95=high,
                   draws=_DRAWS, seed=_SEED)


def report(scores, gates):
    """Report three held panels. Scores alternate +90/-90 in identity order."""
    if len(scores) != 3 or len(gates) != 3:
        raise ValueError('Expected three score matrices and three frozen gate pairs')
    rng = np.random.default_rng(_SEED)
    rows, intervals, draws = [], [], []
    by_scope = {'first': [], 'all': []}
    for panel, (s, (t, h)) in enumerate(zip(scores, gates)):
        s = np.asarray(s)
        if s.shape != (280, 140) or not np.isfinite(s).all() or not np.isfinite([t, h]).all():
            raise ValueError(f'Invalid scores or gates in panel {panel}')
        block = trials(s, 140)
        for scope, part in [('first', block[:1]), ('all', block)]:
            counts, sample = _panel(part, t, h, scope, rng)
            by_scope[scope].append(counts)
            rows.append(dict(panel=panel, scope=scope, t=t, h=h, **counts, pooled_pass=''))
            if scope == 'first':
                draws.append(sample)
                intervals.extend(_intervals(panel, counts, sample))
    for scope, parts in by_scope.items():
        counts = {k: sum(d[k] for d in parts) for k in parts[0]}
        hits, fa, fp = _LIMITS[scope]
        passed = counts['correct'] >= hits and counts['unknown'] <= fa and counts['false_pairs'] <= fp
        rows.append(dict(panel='pooled', scope=scope, t='', h='', **counts, pooled_pass=int(passed)))
        if scope == 'first':
            totals = {k: sum(d[k] for d in draws) for k in draws[0]}
            intervals.extend(_intervals('pooled', counts, totals))
    save(ROOT/'validation-counts.csv', rows)
    save(ROOT/'validation-intervals.csv', intervals)
    return rows, intervals
