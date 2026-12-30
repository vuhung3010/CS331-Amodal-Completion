// Only allow frozen, anonymous study assets. No response collection or method key.
export function createWorker(pages, hashes, studyID, uploadsEnabled = false) {
  const prefix = studyID + '/';
  const text = (message, status) => new Response(message, {status, headers:{'Cache-Control':'no-store'}});
  const known = path => Object.hasOwn(hashes, path);
  return {
    async fetch(request, env) {
      const url = new URL(request.url), path = url.pathname.slice(1);
      if (path.startsWith('__maintenance/images/')) {
        if (!uploadsEnabled || !env.IMAGE_UPLOAD_KEY || request.headers.get('X-Image-Upload-Key') !== env.IMAGE_UPLOAD_KEY) return text('Not found', 404);
        const asset = path.slice('__maintenance/images/'.length);
        if (request.method !== 'PUT') return text('Method not allowed', 405);
        if (!known(asset)) return text('Unknown image', 400);
        const size = Number(request.headers.get('Content-Length'));
        if (!Number.isInteger(size) || size < 1 || size > 2 * 1024 * 1024) return text('Invalid image size', 413);
        const bytes = await request.arrayBuffer();
        if (bytes.byteLength !== size) return text('Incomplete image', 400);
        const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
        const sha = Array.from(digest, b => b.toString(16).padStart(2,'0')).join('');
        if (sha !== hashes[asset]) return text('Image hash mismatch', 422);
        const key = prefix + asset;
        const existing = await env.BUCKET.head(key);
        if (!existing || existing.customMetadata?.sha256 !== sha || existing.size !== size) {
          await env.BUCKET.put(key, bytes, {sha256:digest.buffer, httpMetadata:{contentType:'image/webp'}, customMetadata:{sha256:sha}});
        }
        return Response.json({path:asset,sha256:sha,bytes:size}, {headers:{'Cache-Control':'no-store'}});
      }
      if (!['GET','HEAD'].includes(request.method)) return text('Method not allowed', 405);
      if (known(path)) {
        const image = request.method === 'HEAD' ? await env.BUCKET.head(prefix + path) : await env.BUCKET.get(prefix + path);
        if (!image) return text('Image is not ready. Please retry shortly.', 503);
        if (image.customMetadata?.sha256 !== hashes[path]) return text('Image integrity error', 503);
        const headers = {'Content-Type':'image/webp','Content-Length':String(image.size),
          'Cache-Control':'public, max-age=86400, no-transform','ETag':'"'+hashes[path]+'"',
          'X-Image-SHA256':hashes[path], 'X-Content-Type-Options':'nosniff'};
        if (request.headers.get('If-None-Match') === headers.ETag) return new Response(null,{status:304,headers});
        return new Response(request.method === 'HEAD' ? null : image.body, {headers});
      }
      const route = path === '' ? 'index.html' : path;
      if (!Object.hasOwn(pages, route)) return text('Not found', 404);
      const [type, body] = pages[route];
      return new Response(request.method === 'HEAD' ? null : body, {headers:{'Content-Type':type,'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff'}});
    }
  };
}
