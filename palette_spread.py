"""From CameraLab after face_palette."""
from face_palette import Local,compare,run,pack,decode,np,threadpool_limits


def spread(q,g,signed):
    x=(q[:,0]-q[:,1])[:,None,None]
    a=g[:,::2]-g[:,1::2]
    if not signed:
        x,a=abs(x),abs(a)
    minus,plus=abs(x-a),abs(x+a)
    m,p=(minus**2).sum(3),(plus**2).sum(3)
    err=np.where((m<p)[...,None],minus,np.where((p<m)[...,None],plus,(minus+plus)/2))
    dist=np.minimum(m,p)
    v=np.log1p(err)
    ties=dist==dist.min(2,keepdims=True)
    close=(v*ties[...,None]).sum(2)/ties.sum(2,keepdims=True)
    return np.dstack([v.mean(2),close])


class Spread(Local):
    fields=['pad','directed','unsigned','signed','add_unsigned','add_signed']

    def __init__(self):
        super().__init__()
        decoded=decode(pack(self.c.reshape(-1,2,2,3))).reshape(-1,2,3)
        for name,c in [('raw',self.c),('decoded',decoded)]:
            print(name,'near uniform',(np.linalg.norm(c[:,0]-c[:,1],axis=1)<5).sum(),flush=True)
        q=np.array([[[0.,0,0],[0,0,0]],[[1,1,0],[0,0,0]]])
        g=np.array([[[0.,0,0],[0,0,0],[0,0,0],[0,0,0]],[[1,-1,0],[0,0,0],[1,-1,0],[0,0,0]]])
        for signed in [False,True]:
            v=spread(q,g,signed)
            assert np.isfinite(v).all() and not v[0,0].any()
            assert np.array_equal(v,spread(q[:,::-1],g,signed))
            assert np.array_equal(v,spread(q,g[:,[1,0,2,3]],signed))

    def distances(self,q,w,g):
        direct=compare(q,w,g)['directed']
        out={'directed':direct}
        for key in ['unsigned','signed']:
            v=spread(q,g,key=='signed')
            assert np.array_equal(v,spread(q[:,::-1],g[:,[2,3,0,1]],key=='signed'))
            out[key]=v
            out['add_'+key]=np.dstack([direct,v])
        return out


if __name__=='__main__':
    with threadpool_limits(1):
        run('palette-spread',Spread)
