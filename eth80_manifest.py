"""Archive member audit only. Does not decode any ETH-80 images."""
import hashlib
import re
import tarfile
from collections import Counter
from pathlib import Path

path=Path('eth80-cropped256.tgz')
with path.open('rb') as file:
    assert hashlib.file_digest(file,'sha256').hexdigest()=='3552a8199bbf011bcc795364496430dbf936816f89b96ddb7a28af67cc6e6c95'
with tarfile.open(path) as archive:
    names=[m.name for m in archive if m.isfile()]
assert len(names)==len(set(names))
ids={n.split('/')[1] for n in names}
expected={f'eth80-cropped256/{i}/{folder}{i}-090-{a:03d}{suffix}.png'
          for i in ids for a in range(0,360,90) for folder,suffix in [('', ''),('maps/','-map')]}
print(len(ids),Counter(re.sub('[0-9]+$','',i) for i in ids))
print(len(names),len(expected),len(expected-set(names)))
assert len(ids)==80 and len(expected)==640 and expected<=set(names)
