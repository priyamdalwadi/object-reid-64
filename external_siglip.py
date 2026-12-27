import encoders as e
import numpy as np
def training():
    a=np.load('features/ext.npz')['images']
    return a[np.arange(len(a))%5!=0]
if __name__=='__main__':
    e.torch.set_num_threads(4)
    e.extract('siglip2',training,'siglip_external')
