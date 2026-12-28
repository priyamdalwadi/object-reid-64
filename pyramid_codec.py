"""Exact signed-shell ranking and greedy directional quantization."""
from math import comb
import numpy as np

V=[[1]+[0]*160 for _ in range(65)]
for n in range(1,65):
    for j in range(1,161):
        V[n][j]=V[n-1][j]+V[n][j-1]+V[n-1][j-1]
K={w:next(j for j,x in enumerate(V[64]) if x>=1<<(8*w))-1 for w in (12,16,20)}
for k in K.values():
    for t in (k,k+1):
        assert V[64][t]==sum(comb(64,j)*comb(t-1,j-1)*2**j for j in range(1,min(t,64)+1))


def rank(row,w):
    if not any(row):
        return bytes(w)
    value=1
    left=K[w]
    for n,z in zip(range(63,-1,-1),row):
        if z:
            rem=left-abs(z)
            value+=V[n][left]+2*sum(V[n][rem+1:left])+(z<0)*V[n][rem]
            left=rem
    assert left==0 and value<=V[64][K[w]]
    return value.to_bytes(w,'little')


def decode(words):
    w=words.shape[1]
    out=np.zeros((len(words),64),int)
    for row,data in zip(out,words):
        r=int.from_bytes(data.tobytes(),'little')-1
        if r<0:
            continue
        left=K[w]
        if r>=V[64][left]:
            raise ValueError('invalid pulse count')
        for n in range(63,-1,-1):
            if r<V[n][left]:
                continue
            r-=V[n][left]
            for j in range(1,left+1):
                block=V[n][left-j]
                if r<2*block:
                    row[63-n]=j if r<block else -j
                    r%=block
                    left-=j
                    break
                r-=2*block
        assert r==left==0
    return out


def encode(x,w):
    a=abs(x.astype(float))
    assert a.shape[1]==64 and np.isfinite(a).all()
    mag=np.zeros(a.shape,int)
    dot=np.zeros(len(x))
    sq=np.zeros(len(x))
    ar=np.arange(len(x))
    for _ in range(K[w]):
        idx=((dot[:,None]+a)/np.sqrt(sq[:,None]+2*mag+1)).argmax(1)
        sq+=2*mag[ar,idx]+1
        dot+=a[ar,idx]
        mag[ar,idx]+=1
    pulses=np.where(x<0,-mag,mag)
    pulses[~a.any(1)]=0
    words=np.frombuffer(b''.join(rank(row,w) for row in pulses.tolist()),'u1').reshape(-1,w)
    assert np.array_equal(pulses,decode(words))
    return words


if __name__=='__main__':
    for w,k in K.items():
        x=np.vstack([np.eye(64),-np.eye(64),np.zeros(64)])
        assert np.array_equal(decode(encode(x,w)),k*x)
        print(w,k)
