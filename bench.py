from zipfile import ZipFile
import cv2, numpy as np
cv2.setNumThreads(1)
with ZipFile('coil.zip') as z:
    imgs={(o,v):cv2.imdecode(np.frombuffer(z.read(f'coil-20-proc/obj{o}__{v}.png'),np.uint8),0)
          for o in range(1,21) for v in range(72)}
assert all(a is not None for a in imgs.values())
