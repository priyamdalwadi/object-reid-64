import csv
import zipfile
from pathlib import Path
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
rows=read('matched43')
pairs=read('matched43-pairs')
out=[]
for track in ['COIL20','ALOI','RGB']:
    for method in ['hamming','independent','pq','hybrid-pq','hybrid-independent','hybrid-orthogonal']:
        x=[r for r in rows if r['track']==track and r['method']==method]
        assert len(set((r['group'],r['angle'],r['split']) for r in x))==len(x)==(180 if track=='RGB' else 60)
        def recall(g,angles):
            a=[int(r['correct']) for r in x if int(r['angle']) in angles and (g==None or r['group']==str(g))]
            return sum(a)/len(a)/9504
        groups=range(len(x)//60)
        ok=all(recall(g,d)>=t for g in groups for d,t in [([160],.85),([0],.98),(range(0,71,10),.8875),([-5,5],.8123),([90],.512)])
        fa=max(int(r['false_accept']) for r in x)/47520
        wrong=max(int(r['wrong']) for r in x)/9504
        pct=lambda y:round(y*100,5)
        record=dict(track=track,method=method,recognition_pct=pct(recall(None,[160])),
            min_group_pct=pct(min(recall(g,[160]) for g in groups)),max_FA_pct=pct(fa),
            max_wrong_pct=pct(wrong),gallery_pass=ok and max(fa,wrong)<.01)
        if track=='RGB':
            p=[r for r in pairs if r['method']==method and r['angle']=='160']
            assert len(p)==20
            hit=sum(int(r['correct']) for r in p)
            err=[int(r['direct_false']) for r in p]
            record.update(pair_hits=hit,pair_R_pct=pct(hit/1440),pair_errors=sum(err),worst_dir_pct=pct(max(err)/72),
                          pair_pass=hit>=.85*1440 and sum(err)<14.4)
        out.append(record)
with open('summary43.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[-1])
    w.writeheader()
    w.writerows(out)
