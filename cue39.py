from hard38 import IDS,IDX,ROOT,np,csv
from rgb30 import selected,cv2

from camera_features import names,desc

def build(ids):
    masks=dict(selected(ROOT/'aloi_mask4.tar',ids))
    dest={i:np.empty((72,len(names))) for i in ids}
    for (i,j),im in selected(ROOT/'aloi_red4_view.tar',ids):
        dest[i][j]=desc(im,masks.pop((i,j)))
    assert not masks
    return np.stack([dest[i] for i in ids])

if __name__=='__main__':
    path=ROOT/'cue39.npy'
    if not path.exists():np.save(path,build(IDS))
    x=np.load(path)
    with open('cue39.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['cue','pair','a05','a95','b05','b95','train95','genuine95','impostor_min','impostor05'])
        for j,name in enumerate(names):
            v=x[:,:,j]
            center=np.median(v[:,IDX],-1)
            q=np.roll(v,-32,axis=1)
            true=abs(q-center)
            for a,b in [(1,248),(676,942)]:
                i,k=IDS.index(a),IDS.index(b)
                bad=abs(q[[i,k]]-center[[k,i]])
                row=[*np.percentile(v[i],[5,95]),*np.percentile(v[k],[5,95]),
                     np.percentile(true[:60],95),np.percentile(true[[i,k]],95),bad.min(),np.percentile(bad,5)]
                w.writerow([name,f'{a}-{b}',*row])
                if j<15 or row[-1]>row[-3]:print(name,a,np.round(row,3))
