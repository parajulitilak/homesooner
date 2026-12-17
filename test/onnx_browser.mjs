import { createRequire } from 'module'; const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const b = await chromium.launch({ args: ['--no-sandbox'] }); const p = await b.newPage();
p.on('pageerror', (e) => console.log('PAGE ERROR', e.message));
await p.goto('http://127.0.0.1:8765/test/onnx_browser.html'); await p.waitForFunction(() => window.ready);
const r = await p.evaluate(() => window.run()); await b.close();
console.log(`browser rows=${r.n}  max abs diff vs Python ONNX = ${r.worst.toExponential(2)}`);
console.log(`model load ${r.tLoad.toFixed(0)} ms, inference for ${r.n} listings ${r.tRun.toFixed(1)} ms`);
