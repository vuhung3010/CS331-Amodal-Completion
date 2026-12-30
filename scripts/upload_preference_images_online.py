"""Upload only frozen anonymous images, then verify their public bytes.

Run on the machine holding the packet. The temporary upload key enters through
hidden stdin, never command arguments, files, receipts, or source.
"""
import argparse
import concurrent.futures
import getpass
import hashlib
import http.client
import json
from pathlib import Path
import threading
import time
import urllib.parse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--packet-dir', type=Path, required=True)
parser.add_argument('--url', required=True)
parser.add_argument('--workers', type=int, default=12)
parser.add_argument('--limit', type=int)
args = parser.parse_args()
base = args.packet_dir.resolve()
result_dir = base / 'mobile-hosting'
result_dir.mkdir(exist_ok=True)
study = json.loads((base/'dist/study.json').read_bytes())
text = (base/'dist/integrity.js').read_text(encoding='utf-8')
hashes = json.loads(text.split('=',1)[1].strip().removesuffix(';'))
paths = [p for case in study['cases'] for p in case['files'].values()]
assert len(paths) == len(set(paths)) == len(hashes) == 8262
assert set(paths) == set(hashes)
origin = urllib.parse.urlsplit(args.url)
assert origin.scheme == 'https' and not origin.path.strip('/') and not origin.query
key = getpass.getpass('Ready for temporary image upload key (input is hidden): ')
local = threading.local()


def connection():
    if not getattr(local,'connection',None):
        local.connection = http.client.HTTPSConnection(origin.netloc, timeout=90)
    return local.connection


def request(method, path, data=None, headers=None):
    conn = connection()
    conn.request(method,path,body=data,headers=headers or {})
    response = conn.getresponse()
    body = response.read()
    return response.status, dict(response.getheaders()), body


def one(path):
    data = (base/'dist'/path).read_bytes()
    expected = hashes[path]
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Local frozen hash mismatch: '+path)
    for attempt in range(3):
        try:
            status, _, body = request('PUT','/__maintenance/images/'+path,data,
                                      {'X-Image-Upload-Key':key,'Content-Type':'image/webp'})
            if status != 200:
                raise RuntimeError('Upload HTTP '+str(status)+' for '+path)
            reply = json.loads(body)
            if reply.get('sha256') != expected or reply.get('bytes') != len(data):
                raise ValueError('Upload verification mismatch: '+path)
            # Independent read through the public route, without upload authorization.
            status, _, body = request('GET','/'+path+'?verify='+expected)
            if status != 200 or hashlib.sha256(body).hexdigest() != expected:
                raise ValueError('Public image verification mismatch: '+path)
            return {'path':path,'sha256':expected,'bytes':len(data)}
        except Exception:
            if getattr(local,'connection',None):
                local.connection.close(); local.connection = None
            if attempt == 2:
                raise
            time.sleep(1+attempt)


receipt_path = result_dir / ('online-image-preview.json' if args.limit else 'online-images.json')
previous = json.loads(receipt_path.read_bytes()) if receipt_path.exists() else {}
assert not previous or previous.get('study_id') == study['study_id']
completed = {row['path']:row for row in previous.get('images',[]) if row['sha256']==hashes.get(row['path'])}
selected = paths[:args.limit] if args.limit else paths
started = time.time()


def save(status):
    receipt = {'status':status,'study_id':study['study_id'],'url':args.url,
               'expected':len(selected),'verified':len(completed),'bytes':sum(x['bytes'] for x in completed.values()),
               'images':[completed[p] for p in selected if p in completed], 'updated_at':time.time(),
               'verification':'Exact SHA256 of every uploaded image and independent public GET'}
    temp = receipt_path.with_suffix('.tmp')
    temp.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    temp.replace(receipt_path)


save('uploading')
with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
    futures = {pool.submit(one,p):p for p in selected if p not in completed}
    try:
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            completed[row['path']] = row
            if len(completed)%100==0 or len(completed)==len(selected):
                save('uploading')
                print(json.dumps({'verified':len(completed),'expected':len(selected),'elapsed_seconds':round(time.time()-started,1)}),flush=True)
    except BaseException:
        for future in futures: future.cancel()
        save('incomplete')
        raise
assert len(completed) == len(selected)
save('passed')
print(json.dumps({'status':'passed','verified':len(completed),'receipt':str(receipt_path)}),flush=True)
