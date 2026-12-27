from hard38 import IDS,IDX,ROOT,np,csv
from rgb30 import selected,cv2

names='height width area center aspect top bottom satpos glow red green blue bright spread sat'.split()+[f'{k}{i}' for k in ['w','l','s'] for i in range(8)]
def desc(im,m):
    valid=(m>0)&(im.max(2)>10)
    if not valid.any():valid=im.max(2)>10
    if not valid.any():return np.zeros(len(names))
    r,c=np.where(valid)
    height,width=np.ptp(r)+1,np.ptp(c)+1
    pos=(r-r.min()+.5)/height
    rgb=im[valid,::-1].astype(float)
    value=rgb.max(-1)
    sat=np.ptp(rgb,axis=1)/value
    hit=sat>=.4
    satpos=pos[hit].mean() if hit.any() else .5
    glow=np.average(pos,weights=value)
    groups=(pos*8).astype(int)
    width_profile=np.bincount(groups,minlength=8)*8/height/width
    def profile(x):
        return np.bincount(groups,weights=x,minlength=8)/np.maximum(1,np.bincount(groups,minlength=8))
    return np.r_[height,width,len(r),pos.mean(),width/height,r.min(),r.max(),satpos,glow,
                 rgb.mean(0),value.mean(),value.std(),sat.mean(),width_profile,profile(value),profile(sat)]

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
