"""Run from repository root. Select before extracting verifier features."""
import random, json, sys
from pathlib import Path
import numpy as np
from screen41 import NEW, IDS, aloi, screen
from rgb30 import prepare, cache
from cue39 import build

excluded=set(IDS+NEW+aloi.IDS)
assert len(excluded)==300
fresh=random.Random(44).sample(sorted(set(range(1,1001))-excluded),120)
panels=[fresh[:60],fresh[60:]]
lock=Path('v2/ids.json')

def main():
    if sys.argv[1]=='screen':
        lock.write_text(json.dumps(panels,indent=1)+'\n')
        for j,ids in enumerate(panels):
            screen(ids,f'v2/pairs{j}')
    elif sys.argv[1]=='extract':
        assert json.loads(lock.read_text())==panels
        seen=set()
        with aloi.threadpool_limits(1):
            prepare(fresh)
            for i in IDS+NEW+fresh:
                with np.load(cache(i)) as f:
                    keys=set(f['hashes'].tolist())
                    assert len(keys)==72 and not (keys&seen)
                    seen.update(keys)
            np.save('features/cue44.npy',build(fresh))
        print(len(seen),'unique RGB frames')
    else:
        raise ValueError('screen or extract')
if __name__=='__main__':main()
