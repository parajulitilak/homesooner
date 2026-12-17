import { createRequire } from 'module'; import fs from 'fs'; const require = createRequire(import.meta.url);
const { chromium, devices } = require('playwright');
const ROOT = new URL('../', import.meta.url).pathname;
const C = JSON.parse(fs.readFileSync(`${ROOT}test-results/ui_photos/case.json`, 'utf8'));
const OUT = `${ROOT}test-results`;
const b = await chromium.launch({ args: ['--no-sandbox'] });
async function session(ctxOpts, shot) {
  const ctx = await b.newContext(ctxOpts), p = await ctx.newPage(), errs = [];
  p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto('http://127.0.0.1:8766/?clip=local');
  await p.waitForSelector('#score:not([hidden])');
  const t0 = Date.now(); await p.waitForFunction(() => document.querySelector('#clipStatus').textContent.includes('ready'), null, { timeout: 120000 });
  const clipMs = Date.now() - t0;
  const L = C.listing;
  await p.check(`input[name=Type][value="${L.Type}"]`);
  for (const [k, v] of Object.entries(L)) { if (k === 'Type') continue; const el = await p.$(`[name=${k}]`); if (!el) continue;
    const tag = await el.evaluate((e) => e.tagName); if (tag === 'SELECT') await el.selectOption(v); else await el.fill(v); }
  await p.setInputFiles('#photos', C.files);
  await p.waitForFunction(() => document.querySelectorAll('.thumb').length === 3);
  await p.waitForTimeout(6000);
  const strength = await p.textContent('#strength');
  const fixes = await p.$$eval('#fixes li', (ls) => ls.map((l) => l.innerText.replace(/\n/g, ' | ')));
  const cover = await p.$$eval('#coverRank figcaption', (fs) => fs.map((f) => f.textContent));
  await p.fill('#donateLink', 'https://example.org/donate/biscuit'); await p.click('#makeCard'); await p.waitForTimeout(500);
  await p.screenshot({ path: `${OUT}/${shot}`, fullPage: true });
  const card = await p.$eval('#cardPreview', (i) => i.src); fs.writeFileSync(`${OUT}/card_${shot}`, Buffer.from(card.split(',')[1], 'base64'));
  await ctx.close(); return { strength, fixes, cover, clipMs, errs };
}
const desk = await session({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 }, 'ui_desktop.png');
console.log('DESKTOP strength:', desk.strength, '| CLIP load ms:', desk.clipMs); console.log(' fixes:', desk.fixes); console.log(' cover ranking:', desk.cover); console.log(' errors:', desk.errs);
const mob = await session({ ...devices['iPhone 13'] }, 'ui_mobile.png');
console.log('MOBILE strength:', mob.strength, '| errors:', mob.errs);
await b.close();
