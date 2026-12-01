"""Verify archived generated inputs against the release SHA-256 manifest."""
import argparse,hashlib,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--artifacts',type=Path,required=True)
 p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'reproduction/artifacts_manifest.json')
 a=p.parse_args(); entries=json.loads(a.manifest.read_text(encoding='utf8'))['files']
 failures=[]
 for x in entries:
  f=a.artifacts/x['path']
  if not f.is_file() or f.stat().st_size!=x['bytes']:failures.append(x['path']+': missing/size');continue
  h=hashlib.sha256()
  with f.open('rb') as stream:
   for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
  if h.hexdigest()!=x['sha256']:failures.append(x['path']+': hash')
 print(json.dumps({'files':len(entries),'failures':failures},indent=2))
 raise SystemExit(bool(failures))
if __name__=='__main__':main()
