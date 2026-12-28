import transfer_pool
from transfer_pool import csv,cf,fingerprint,Counter,download
CATS={'LIGHT_FIXTURE':100,'PILLOW':100,'PLANTER':55,'STOOL_SEATING':45}

def prepare():
    transfer_pool.CATS=list(CATS); pool=transfer_pool.groups()
    print({k:len(v) for k,v in pool.items()},flush=True)
    earlier=[]
    for f in ['views.csv','sneakers.csv','aux-all.csv','reserve.csv','transfer-sample.csv','opposite.csv']:
        earlier.extend(r['file'] for r in csv.DictReader(open(f,encoding='utf8')))
    with cf.ThreadPoolExecutor(12) as workers:
        marks=list(workers.map(fingerprint,earlier))
        print(len(marks),'prior images',flush=True)
        with open('final-sample.csv','w',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['category','role','direction','spin','degrees','file','sha256','url'])
            for cat in CATS:
                count=0
                excluded=Counter()
                for start in range(0,len(pool[cat]),24):
                    jobs=[(k,i) for k in pool[cat][start:start+24] for i in (0,18,36,54)]
                    results=list(workers.map(download,jobs))
                    for offset in range(0,len(results),4):
                        batch=results[offset:offset+4]
                        if not all(batch):
                            excluded['missing']+=1
                            continue
                        new=[fingerprint(row[2]) for row in batch]
                        if any((a^b).bit_count()<=4 for a in new for b in marks):
                            excluded['duplicate']+=1
                            continue
                        marks.extend(new)
                        for r in batch:
                            writer.writerow([cat,'known' if count<22 else 'absent' if count<22+CATS[cat] else 'ref',90 if count%2==0 else 270,*r])
                        count+=1
                        if count==34+CATS[cat]:
                            break
                    print(cat,count,excluded,flush=True)
                    f.flush()
                    if count==34+CATS[cat]:
                        break


if __name__=='__main__':
    prepare()

