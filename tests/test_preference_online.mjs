import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createWorker} from '../sites/amodal-preference/worker/handler.mjs';
const bytes = Buffer.from('frozen lossless image fixture');
const sha = createHash('sha256').update(bytes).digest('hex');
const path = 'assets/P0001-A.webp';
function fixture(uploads = true) {
  const objects = new Map(); let writes = 0;
  const bucket = {
    async head(key) { return objects.get(key); },
    async get(key) { const v=objects.get(key); return v ? {...v,body:bytes} : null; },
    async put(key, data, options) {
      writes++; assert.equal(createHash('sha256').update(Buffer.from(data)).digest('hex'), sha);
      objects.set(key,{size:data.byteLength,customMetadata:options.customMetadata});
    }
  };
  const worker=createWorker({'index.html':['text/html','Reviewer']},{[path]:sha},'qa-online',uploads);
  const env={BUCKET:bucket,IMAGE_UPLOAD_KEY:'TEST_ONLY'};
  return {objects,worker,env,writes:()=>writes,fetch:(route,init)=>worker.fetch(new Request('https://review.test/'+route,init),env)};
}
function put(data=bytes,key='TEST_ONLY') {
  return {method:'PUT',body:data,headers:{'X-Image-Upload-Key':key,'Content-Length':String(data.length)}};
}
test('public visitors cannot write, unknown paths cannot enter storage, corrupt bytes are rejected',async()=>{
  const f=fixture();
  assert.equal((await f.fetch('__maintenance/images/'+path,put(bytes,'wrong'))).status,404);
  assert.equal((await f.fetch('__maintenance/images/COORDINATOR_ONLY/key.json',put())).status,400);
  assert.equal((await f.fetch('__maintenance/images/'+path,put(Buffer.from('bad')))).status,422);
  assert.equal(f.writes(),0);
});
test('verified uploads are idempotent and public GET and HEAD preserve bytes and hashes',async()=>{
  const f=fixture();
  for(let i=0;i<2;i++) assert.equal((await f.fetch('__maintenance/images/'+path,put())).status,200);
  assert.equal(f.writes(),1);
  const get=await f.fetch(path);
  assert.equal(get.headers.get('X-Image-SHA256'),sha);
  assert.deepEqual(Buffer.from(await get.arrayBuffer()),bytes);
  const head=await f.fetch(path,{method:'HEAD'});
  assert.equal(head.headers.get('Content-Length'),String(bytes.length));
  assert.equal((await head.arrayBuffer()).byteLength,0);
  assert.equal((await f.fetch(path,{headers:{'If-None-Match':'"'+sha+'"'}})).status,304);
});
test('missing or inconsistent storage disables images, while final build removes upload access',async()=>{
  const f=fixture(false);
  assert.equal((await f.fetch(path)).status,503);
  assert.equal((await f.fetch('__maintenance/images/'+path,put())).status,404);
  f.objects.set('qa-online/'+path,{size:bytes.length,customMetadata:{sha256:'bad'}});
  assert.equal((await f.fetch(path)).status,503);
  assert.equal(await (await f.fetch('')).text(),'Reviewer');
  assert.equal((await f.fetch('COORDINATOR_ONLY/key.json')).status,404);
  assert.equal((await f.fetch(path,{method:'POST'})).status,405);
});
