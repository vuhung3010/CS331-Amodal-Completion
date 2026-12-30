import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
const root = process.cwd();
// Preserve the previous generated static output. The source and frozen packets remain intact.
if (fs.existsSync('dist/index.html') && !fs.existsSync('dist/server/index.js')) {
  if (fs.existsSync('legacy-static-dist')) throw new Error('Reconcile preserved static output before building.');
  fs.renameSync('dist', 'legacy-static-dist');
}
const pages = {}, types = {'.html':'text/html; charset=utf-8','.js':'application/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json'};
function collect(folder) {
  for (const name of fs.readdirSync(folder)) {
    const file = path.join(folder, name);
    if (fs.statSync(file).isDirectory()) collect(file);
    else {
      const route = path.relative('out',file).replaceAll(path.sep,'/');
      if (!types[path.extname(file)] || /COORDINATOR|key\.json|metrics/i.test(route)) throw new Error('Unexpected public file: '+route);
      pages[route] = [types[path.extname(file)],fs.readFileSync(file,'utf8')];
    }
  }
}
collect('out');
const context = {window:{}};
vm.runInNewContext(fs.readFileSync('out/integrity.js','utf8'),context);
const hashes = context.window.PREFERENCE_HASHES;
const study = JSON.parse(fs.readFileSync('out/study.json','utf8'));
const paths = study.cases.flatMap(c=>Object.values(c.files));
if(paths.length!==8262 || new Set(paths).size!==8262 || Object.keys(hashes).length!==paths.length || paths.some(p=>!hashes[p])) throw new Error('Incomplete frozen image inventory');
const handler = fs.readFileSync('worker/handler.mjs','utf8').replace('export function createWorker', 'function createWorker');
// Upload access is opt-in for provisioning and is removed in the final build.
const uploads = process.argv.includes('--provision');
fs.mkdirSync('dist/server',{recursive:true}); fs.mkdirSync('dist/.openai',{recursive:true});
fs.writeFileSync('dist/server/index.js',handler+'\nconst pages='+JSON.stringify(pages)+';\nconst hashes='+JSON.stringify(hashes)+';\nexport default createWorker(pages,hashes,'+JSON.stringify(study.study_id)+','+uploads+');\n');
fs.copyFileSync('.openai/hosting.json','dist/.openai/hosting.json');
console.log(JSON.stringify({pages:Object.keys(pages).length,images:paths.length,uploads,worker_bytes:fs.statSync('dist/server/index.js').size}));
