"""Apply the prespecified shortfall rule after sampling, before image encoding."""
from final_pool import CATS,csv

CATS=dict(CATS,PILLOW=99)

if __name__=='__main__':
    rows=list(csv.DictReader(open('final-sample.csv')))
    for cat,n in CATS.items():
        group=[r for r in rows if r['category']==cat]
        assert len(group)==4*(34+n)
        for r in group[-48:]:
            r['role']='ref'
    with open('final-eligible.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
