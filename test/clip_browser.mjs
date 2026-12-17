import { createRequire } from 'module'; import fs from 'fs'; const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const py = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const b = await chromium.launch({ args: ['--no-sandbox'] }); const p = await b.newPage();
p.on('pageerror', (e) => console.log('PAGE ERROR', e.message));
await p.goto('http://127.0.0.1:8765/test/clip_browser.html'); await p.waitForFunction(() => window.ready);
const r = await p.evaluate(([ids, m]) => window.run(ids, m), [Object.keys(py), process.argv[3]]); await b.close();
let dSum = 0, dSq = 0, minCos = 1, maxAbs = 0;
for (const id of Object.keys(py)) {
  const a = py[id], j = r.out[id];
  dSum = Math.max(dSum, Math.abs(a.sum - j.sum)); dSq = Math.max(dSq, Math.abs(a.sumsq - j.sumsq));
  let d = 0, na = 0, nb = 0; a.emb.forEach((v, i) => { d += v * j.emb[i]; na += v * v; nb += j.emb[i] ** 2; maxAbs = Math.max(maxAbs, Math.abs(v - j.emb[i])); });
  minCos = Math.min(minCos, d / Math.sqrt(na * nb));
}
console.log(`photos: ${Object.keys(py).length}`);
console.log(`preprocessed tensor: max |sum diff| ${dSum.toExponential(2)}, max |sumsq diff| ${dSq.toExponential(2)}`);
console.log(`embedding: min cosine(py, browser) ${minCos.toFixed(8)}, max abs diff ${maxAbs.toExponential(2)}`);
console.log(`browser timing per photo: preprocess ${r.msPrep.toFixed(0)} ms, CLIP inference ${r.msRun.toFixed(0)} ms`);
