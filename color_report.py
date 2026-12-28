"""Summarize paired trials. Unknown misses never count as rejections."""
import csv
from pathlib import Path
from collections import defaultdict

root=Path(__file__).resolve().parent
with (root/'color-trials.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==24*3*4*7
groups=defaultdict(list)
for row in rows:
    groups[row['group'],row['mode'],row['gain']].append(row)
with (root/'color-summary.csv').open('w',newline='') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['group','mode','gain','hits','wrong_id','known_invalid','false_accepts','unknown_scored','repeat_hits'])
    for (group,mode,gain),items in groups.items():
        known=[r for r in items if r['role']=='known']
        unknown=[r for r in items if r['role']=='unknown' and r['prediction']!='invalid']
        repeat=[r for r in items if r['role']=='repeat']
        assert len(known)==24
        hits=lambda data:sum(r['prediction']==r['expected'] for r in data)
        out.writerow([group,mode,gain,hits(known),sum(r['prediction'] in ('A','B') for r in known)-hits(known),
                      sum(r['prediction']=='invalid' for r in known),len(unknown)-hits(unknown),len(unknown),
                      hits(repeat) if repeat else ''])
