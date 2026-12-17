import { createRequire } from 'module'; import fs from 'fs';
const require = createRequire(import.meta.url); const { chromium } = require('playwright');
const py = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const b = await chromium.launch({ args: ['--no-sandbox'] }); const p = await b.newPage();
await p.goto('http://127.0.0.1:8765/test/parity_image.html'); await p.waitForFunction(() => window.ready);
const js = await p.evaluate((ids) => window.runParity(ids), Object.keys(py));
await b.close();
const keys = Object.keys(Object.values(py)[0]); const worst = {}, rel = {};
for (const id of Object.keys(py)) for (const k of keys) {
  const d = Math.abs(js[id][k] - py[id][k]); worst[k] = Math.max(worst[k] || 0, d);
  rel[k] = Math.max(rel[k] || 0, d / (Math.abs(py[id][k]) + 1e-9));
}
console.log(`images compared: ${Object.keys(py).length}`);
for (const k of keys) console.log(`  ${k.padEnd(16)} max abs diff ${worst[k].toExponential(2)}   max rel diff ${rel[k].toExponential(2)}`);
