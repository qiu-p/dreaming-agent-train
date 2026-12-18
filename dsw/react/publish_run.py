"""Write only experiment artifacts under the corresponding OSS prefix, manifest last."""
import json,os,hashlib,shutil,sys,tarfile,time
from pathlib import Path
root=Path(__file__).resolve().parent
prefix=Path('/mnt/data/dreaming-agent/smoke-1211')
assert os.path.ismount('/mnt/data')
def transfer(source,dest):
    if not source.is_file() or source.is_symlink():raise ValueError(source)
    dest.parent.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256()
    with source.open('rb') as src,dest.open('wb') as dst:
        for part in iter(lambda:src.read(4194304),b''):
            digest.update(part);dst.write(part)
    if dest.stat().st_size!=source.stat().st_size:raise RuntimeError('OSS size mismatch')
    return {'sha256':digest.hexdigest(),'size':source.stat().st_size}
def preflight():
    names=['paired.zip','boot.py','upstream.sh','fetch14.py','paths.sh','testenv.sh','logs/config2.log','logs/regression.log','logs/preflight-train.log','logs/preflight-helper.log','logs/testenv.log','model_verified.json','logs/check3.log','runs/check-sync/recipe.yaml','runs/check-async/recipe.yaml','runs/check-sync/order.json','runs/check-async/order.json']
    dst=prefix/'setup'
    manifest={n:transfer(root/n,dst/n) for n in names if (root/n).is_file()}
    (dst/'setup.json').write_text(json.dumps(manifest,indent=2))
    print('OSS preparation files',len(manifest),dst)
def publish(tag):
    src=root/'runs'/tag
    assert src.parent==root/'runs' and tag and tag not in ('.','..')
    dst=prefix/tag
    if (dst/'complete.json').exists():raise FileExistsError('Already published')
    manifest={}
    assert (src/'summary.json').is_file() and (src/'ended').is_file()
    paths=['recipe.yaml','overrides.json','selected.json','submitted.json','metrics.jsonl','gpu.csv','order.json','started','ended','summary.json','verified.json']
    for n in ('helper-settings.json','executor-comparison.json','executor-dashboard.html','executor-source.zip'):
        if (src/n).is_file():paths.append(n)
    for n in paths:manifest[n]=transfer(src/n,dst/n)
    from dreaming_agent_train.data.catalog import Catalog
    backup=src/'catalog-backup.sqlite'
    if not backup.exists():Catalog(src/'tasks.sqlite').backup(backup)
    manifest[backup.name]=transfer(backup,dst/backup.name)
    with tarfile.open(src/'episodes.tar.gz','w:gz',compresslevel=2) as tar:
        for p in (src/'episodes').glob('*/*/*'):
            if p.name in {'actions.jsonl','state.json','receipt.json','reader.jsonl','api.jsonl','turns.jsonl','errors.jsonl'} and p.is_file() and not p.is_symlink():
                tar.add(p,arcname=p.relative_to(src),recursive=False)
    manifest['episodes.tar.gz']=transfer(src/'episodes.tar.gz',dst/'episodes.tar.gz')
    for p in (src/'checkpoint').rglob('*'):
        if p.is_file() and not p.is_symlink() and 'gateway' not in p.relative_to(src).parts:
            n=str(p.relative_to(src));manifest[n]=transfer(p,dst/n)
    (dst/'complete.json').write_text(json.dumps(manifest,indent=2))
    print('saved',dst)
if __name__=='__main__':
    preflight() if sys.argv[1]=='--setup' else publish(sys.argv[1])

