"""Build static local viewer with no network requests or dependency on a web server."""
from pathlib import Path
import json,gzip,re
root=Path(__file__).resolve().parent
d=json.loads((root/'comparison.json').read_bytes())
v=json.loads(gzip.decompress((root/'viewer.json.gz').read_bytes()))
assert len(v)==64
for run in d.values():
    for e in run['episodes']:
        assert e['qid']==v[e['episode']]['q']
def js(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
page=(root/'viewer.html').read_text(encoding='utf-8').replace('__DATA__',js(d),1).replace('__VIEW__',js(v),1)
assert page.count('</script>')==1
assert not re.search(r'(?:ark-|sk-)[a-zA-Z0-9_-]{20,}|Bearer\s+\S{12,}',page)
dest=root/'builder-dashboard.html'
dest.write_text(page,encoding='utf-8')
print(dest,len(page))

