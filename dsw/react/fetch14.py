import os,json,hashlib,time,concurrent.futures,requests,pathlib,shutil
base=pathlib.Path('models/Qwen3-14B'); base.mkdir(exist_ok=True,parents=True)
def download(f):
 p=base/f['Path']; n=f['Size']; tmp=p.with_suffix(p.suffix+'.partial')
 if p.is_file() and p.stat().st_size==n:return
 url='https://modelscope.cn/models/Qwen/Qwen3-14B/resolve/'+f['Revision']+'/'+f['Path']
 for i in range(15):
  try:
   off=tmp.stat().st_size if tmp.exists() else 0
   if off<n:
    with requests.get(url,stream=True,headers={'Range':f'bytes={off}-'} if off else {},timeout=(20,90)) as res:
     res.raise_for_status()
     if res.status_code==206:assert res.headers['Content-Range'].startswith('bytes '+str(off)+'-')
     with tmp.open('ab' if res.status_code==206 else 'wb') as out:
      for chunk in res.iter_content(1048576):out.write(chunk)
   assert tmp.stat().st_size==n
   with tmp.open('rb') as fh:digest=hashlib.file_digest(fh,'sha256').hexdigest()
   if digest!=f['Sha256'].lower():tmp.rename(str(tmp)+'.bad'+str(i)); raise ValueError('checksum')
   tmp.rename(p);print(time.strftime('%T'),p.name,n,'verified',flush=True);return
  except Exception as e:print(p.name,type(e).__name__,i,flush=True);time.sleep(min(3*i+2,20))
 raise RuntimeError(str(p))
files=[f for f in json.load(open('downloads/model.json'))['Data']['Files'] if f['Path'].endswith(('.json','.txt','.safetensors'))]
with concurrent.futures.ThreadPoolExecutor(10) as pool:list(pool.map(download,files))
print('MODEL_READY',flush=True)
