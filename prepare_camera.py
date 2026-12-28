"""Build local-only shared banks from the original COIL and ALOI feature caches."""
import numpy as np
from score30 import banks,aloi
if __name__=='__main__':
    with aloi.threadpool_limits(1):
        (u,v),(x,y)=banks(True)
        np.savez('features/live_banks.npz',u=u,v=v,x=x,y=y)
