"""Read back the uploaded checkpoint and compare SHA256 for every manifest entry."""
import json,os,hashlib,sys
from pathlib import Path
base=Path('/mnt/data/dreaming-agent/smoke-1211')
assert os.path.ismount('/mnt/data')
for tag in sys.argv[1:]:
 d=base/tag
 assert d.parent==base and tag not in ['.','..']
 metadata=json.loads((d/'complete.json').read_bytes())
 size=0
 for name,expected in metadata.items():
    p=d/name
    assert p.resolve().is_relative_to(d.resolve())
    assert p.stat().st_size==expected['size']
    with p.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==expected['sha256'],name
    size+=expected['size']
 print('OSS_VERIFIED',tag,len(metadata),size,flush=True)
