"""Summarize paired trials. Unknown misses never count as rejections."""
import csv, sys
from camera_core import T
from pathlib import Path
from collections import defaultdict

root=Path(__file__).resolve().parent
second = '--second' in sys.argv
prefix = 'guard' if second else 'color'
n = 36 if second else 24
with (root/f'{prefix}-trials.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==n*(4 if second else 3)*4*7
groups=defaultdict(list)
for row in rows:
    groups[row['group'],row['mode'],row['gain']].append(row)
with (root/f'{prefix}-summary.csv').open('w',newline='') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['group','mode','gain','hits','wrong_id','known_invalid','false_accepts','unknown_scored','repeat_hits']+(['known_veto','unknown_veto'] if second else []))
    for (group,mode,gain),items in groups.items():
        known=[r for r in items if r['role']=='known']
        unknown=[r for r in items if r['role']=='unknown' and r['prediction']!='invalid']
        repeat=[r for r in items if r['role']=='repeat']
        assert len(known)==n
        hits=lambda data:sum(r['prediction']==r['expected'] for r in data)
        def veto(data):
            return sum(float(r['raw_max'])>=T and float(r['decision_max'])<T
                       for r in data if r['prediction']!='invalid')
        out.writerow([group,mode,gain,hits(known),sum(r['prediction'] in ('A','B') for r in known)-hits(known),
                      sum(r['prediction']=='invalid' for r in known),len(unknown)-hits(unknown),len(unknown),
                      hits(repeat) if repeat else '']+([veto(known),veto(unknown)] if second else []))
